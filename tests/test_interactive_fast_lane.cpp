// Host unit tests for interactive request priority, CLI --interactive-slots validation,
// reserved interactive slot partitioning, priority admission, turn fairness, and livelock freedom.
#include "engine/scheduler_policy.h"
#include "qwengine/types.h"
#include "serve/anthropic_messages.h"
#include "serve/cli_common.h"
#include "serve/openai_chat.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_wire_priority_and_cli() {
    serve::RequestLimits limits;
    limits.default_max_tokens = 64;
    const serve::ServeOptions server{};
    const auto options_for = [&](const serve::GenerationRequest& generation) {
        const auto semantics = serve::resolve_prompt_semantics(generation, server);
        return serve::to_request_options(generation, server, semantics);
    };
    const auto refused = [](auto&& fn) {
        try {
            fn();
        } catch (const serve::ApiException&) {
            return true;
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };

    const std::string openai_base = R"("model":"m","messages":[{"role":"user","content":"hi"}])";
    const std::string anthropic_base =
        R"("model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}])";
    for (const std::string& extra : {std::string(), std::string(R"(,"priority":null)"),
                                     std::string(R"(,"priority":"normal")")}) {
        const auto oa = serve::parse_chat_completion_request(
            serve::RequestJson::parse("{" + openai_base + extra + "}"), limits);
        require(oa.generation.priority == RequestPriority::Normal, "openai: default/normal");
        require(options_for(oa.generation).execution.priority == RequestPriority::Normal,
                "openai: normal lowers to engine");
        const auto an = serve::parse_anthropic_messages_request(
            serve::RequestJson::parse("{" + anthropic_base + extra + "}"), limits);
        require(an.generation.priority == RequestPriority::Normal, "anthropic: default/normal");
    }
    {
        const auto oa = serve::parse_chat_completion_request(
            serve::RequestJson::parse("{" + openai_base +
                                      R"(,"priority":"interactive","kv_disk_cache":false})"),
            limits);
        const auto opts = options_for(oa.generation);
        require(opts.execution.priority == RequestPriority::Interactive &&
                    !opts.execution.allow_disk_cache,
                "openai: interactive priority preserves kv_disk_cache=false");
        const auto an = serve::parse_anthropic_messages_request(
            serve::RequestJson::parse("{" + anthropic_base +
                                      R"(,"priority":"interactive","kv_disk_cache":false})"),
            limits);
        const auto an_opts = options_for(an.generation);
        require(an_opts.execution.priority == RequestPriority::Interactive &&
                    !an_opts.execution.allow_disk_cache,
                "anthropic: interactive priority preserves kv_disk_cache=false");
    }
    for (const char* bad : {R"("urgent")", R"("high")", "1", "true", "{}"}) {
        const std::string tail = std::string(R"(,"priority":)") + bad + "}";
        require(refused([&] {
                    serve::parse_chat_completion_request(
                        serve::RequestJson::parse("{" + openai_base + tail), limits);
                }),
                "openai: invalid priority refused");
        require(refused([&] {
                    serve::parse_anthropic_messages_request(
                        serve::RequestJson::parse("{" + anthropic_base + tail), limits);
                }),
                "anthropic: invalid priority refused");
    }

    EngineOptions eo;
    eo.model_dir      = "/tmp/model";
    eo.sequence_slots = 5;
    eo.max_active     = 5;
    const char* val   = "1";
    require(serve::parse_engine_flag("--interactive-slots", [&](const char*) { return val; }, eo),
            "parse --interactive-slots");
    require(eo.interactive_slots == 1, "interactive_slots == 1");
    serve::validate_engine_options(eo);

    eo.interactive_slots = 5;
    require(refused([&] { serve::validate_engine_options(eo); }),
            "interactive_slots == max_active rejected");
    EngineOptions single;
    single.model_dir         = "/tmp/model";
    single.sequence_slots    = 1;
    single.max_active        = 1;
    single.interactive_slots = 1;
    require(refused([&] { serve::validate_engine_options(single); }),
            "interactive_slots with max_active == 1 rejected");
    std::cout << "  wire priority & cli ok\n";
}

void test_queue_admission_and_slot_partition() {
    std::vector<RequestPriority> q = {RequestPriority::Normal, RequestPriority::Normal};
    const std::size_t pos          = engine::queue_insert_index(q, RequestPriority::Interactive);
    require(pos == 0, "interactive inserts ahead of queued normal requests");
    q.insert(q.begin() + static_cast<std::ptrdiff_t>(pos), RequestPriority::Interactive);
    require(engine::queue_insert_index(q, RequestPriority::Interactive) == 1,
            "second interactive preserves FIFO behind first interactive");
    require(engine::queue_insert_index(q, RequestPriority::Normal) == 3, "normal appends at tail");

    const std::vector<RequestPriority> q_norm_only = {RequestPriority::Normal};
    const std::vector<RequestPriority> q_mixed     = {RequestPriority::Normal,
                                                      RequestPriority::Interactive};
    const engine::SlotAvailability four_norm_busy{4, 0, 5, 1, 0, 1};
    require(!engine::find_next_admittable_index(q_norm_only, four_norm_busy).has_value(),
            "5th normal cannot consume the reserved interactive slot");
    const auto pick = engine::find_next_admittable_index(q_mixed, four_norm_busy);
    require(pick.has_value() && *pick == 1, "interactive admits while 4 normal slots are occupied");

    const engine::SlotAvailability shared_three_busy{3, 0, 4, 0, 1, 1};
    const auto pick_shared = engine::find_next_admittable_index(q_norm_only, shared_three_busy);
    require(pick_shared.has_value() && *pick_shared == 0, "shared pool allows normal up to max_active");

    // Spill+finish regression (5/5/1 and 2/2/1): Interactive spilled into normal slot 0 and
    // reserved slot 4 finished first (idle_normal_slots == 0, idle_total_slots == 1).
    const engine::SlotAvailability spill_finish_5{3, 1, 5, 1, 0, 1};
    require(!engine::find_next_admittable_index(q_norm_only, spill_finish_5).has_value(),
            "spill+finish (5/5/1): normal stays queued when [0,4) are all busy");
    const auto spill_pick = engine::find_next_admittable_index(q_mixed, spill_finish_5);
    require(spill_pick.has_value() && *spill_pick == 1,
            "spill+finish (5/5/1): interactive admits into freed reserved slot 4");
    const engine::SlotAvailability spill_finish_2{0, 1, 2, 1, 0, 1};
    require(!engine::find_next_admittable_index(q_norm_only, spill_finish_2).has_value(),
            "spill+finish (2/2/1): normal stays queued when normal slot 0 holds spilled interactive");

    // Exact candidate check matching admittable_waiting() (no PrefillYield thrash past held head).
    const std::vector<RequestPriority> q_held_inter = {RequestPriority::Interactive,
                                                       RequestPriority::Normal};
    const engine::SlotAvailability solo_busy{1, 0, 5, 1, 3, 4};
    const auto held_pick = engine::find_next_admittable_index(q_held_inter, solo_busy);
    require(held_pick.has_value() && *held_pick == 0,
            "next admittable stays on index 0 interactive entry");

    std::vector<engine::SlotCandidate> slots = {
        {.slot = 0, .busy = false, .empty = false, .live_reuse = 0, .last_use = 10},
        {.slot = 1, .busy = true, .empty = false, .live_reuse = 0, .last_use = 11},
        {.slot = 2, .busy = true, .empty = false, .live_reuse = 0, .last_use = 12},
        {.slot = 3, .busy = true, .empty = false, .live_reuse = 0, .last_use = 13},
        {.slot = 4, .busy = false, .empty = true, .live_reuse = 0, .last_use = 1},
    };
    require(engine::select_slot_from_candidates(slots, RequestPriority::Normal, 1) == 0,
            "normal cannot claim reserved interactive slot 4");
    require(engine::select_slot_from_candidates(slots, RequestPriority::Interactive, 1) == 4,
            "interactive picks reserved slot 4 instead of evicting normal slot 0");
    slots[4].busy = true;
    require(engine::select_slot_from_candidates(slots, RequestPriority::Interactive, 1) == 0,
            "interactive may spill to idle normal slot when reserved slot is busy");
    slots[0].busy = true;
    slots[4].busy = false;
    require(engine::select_slot_from_candidates(slots, RequestPriority::Normal, 1) == -1,
            "normal never claims reserved slot 4 during spill+finish");
    require(engine::select_slot_from_candidates(slots, RequestPriority::Interactive, 1) == 4,
            "interactive claims freed reserved slot 4 during spill+finish");
    std::cout << "  queue admission & slot partition ok\n";
}

void test_turn_fairness_and_prefill_livelock_freedom() {
    // 1. Solo PrefillYield jump + prefill policy checks.
    const std::vector<engine::ActiveTurnView> two_pref = {
        {.priority = RequestPriority::Normal, .prefill = true, .runnable = true},
        {.priority = RequestPriority::Interactive, .prefill = true, .runnable = true},
    };
    const auto jump = engine::select_turn(two_pref, 0, 0, 0);
    require(jump.index == 1 && jump.jumped_interactive,
            "interactive prefill jumps immediately ahead of yielding normal prefill at cursor 0");
    require(!engine::is_competing_shared_prefill(RequestPriority::Interactive, true, true, false,
                                                 1.0, 0.0),
            "interactive prefill never counts as competing normal shared prefill");
    require(engine::is_competing_shared_prefill(RequestPriority::Normal, true, true, false, 0.0,
                                                0.0),
            "normal prefill counts as competing normal shared prefill when burst_s == 0");

    const auto p_norm = engine::effective_prefill_policy(RequestPriority::Normal, true, 1.0, 0.5);
    require(p_norm.share <= 0.25 && p_norm.burst_s == 0.0,
            "normal prefill throttled while interactive request is active");
    const auto p_inter =
        engine::effective_prefill_policy(RequestPriority::Interactive, true, 0.5, 0.5);
    require(p_inter.share == 1.0, "interactive prefill is never throttled");
    const auto p_idle = engine::effective_prefill_policy(RequestPriority::Normal, false, 1.0, 0.5);
    require(p_idle.share == 1.0 && p_idle.burst_s == 0.5,
            "normal prefill unchanged when no interactive request is active");

    // 2. Multi-interactive + Normal decode fairness.
    {
        const std::vector<engine::ActiveTurnView> three = {
            {.priority = RequestPriority::Normal, .prefill = false, .runnable = true},
            {.priority = RequestPriority::Interactive, .prefill = true, .runnable = true},
            {.priority = RequestPriority::Interactive, .prefill = true, .runnable = true},
        };
        std::size_t cur = 0, istart = 0, istreak = 0, hits[3] = {0, 0, 0};
        for (int t = 0; t < 10; ++t) {
            const auto tp = engine::select_turn(three, cur, istart, istreak);
            ++hits[tp.index];
            istart           = tp.next_inter_start;
            const bool is_ip = three[tp.index].priority == RequestPriority::Interactive &&
                               three[tp.index].prefill;
            istreak = engine::next_inter_streak(istreak, is_ip, true, !three[tp.index].prefill, true, true);
            if (!tp.jumped_interactive) cur = (tp.index + 1) % three.size();
        }
        require(hits[0] >= 2 && hits[1] >= 3 && hits[2] >= 3,
                "normal decode and both interactive prefills all make bounded fair progress");
    }

    // 3. Lone ready Normal decoder with batching enabled (batch_round returns false for ready < 2)
    // progresses strictly within <= 4 interactive prefill turns (never 8).
    {
        const std::vector<engine::ActiveTurnView> lone_dec = {
            {.priority = RequestPriority::Normal, .prefill = false, .runnable = true},
            {.priority = RequestPriority::Interactive, .prefill = true, .runnable = true},
        };
        std::size_t c = 0, is = 0, st = 0, inter_between = 0, max_inter = 0, norm_steps = 0;
        bool ro = false;
        for (int iter = 0; iter < 30; ++iter) {
            const auto tp = engine::select_turn(lone_dec, c, is, st);
            if (c == 0 && !ro && !tp.jumped_interactive && tp.index == c) {
                ro = true;
                continue;  // batch_round() ran 0 steps -> st unchanged
            }
            is               = tp.next_inter_start;
            const bool is_ip = lone_dec[tp.index].priority == RequestPriority::Interactive &&
                               lone_dec[tp.index].prefill;
            if (is_ip) max_inter = std::max(max_inter, ++inter_between);
            else { ++norm_steps; inter_between = 0; }
            st = engine::next_inter_streak(st, is_ip, true, !lone_dec[tp.index].prefill, true, true);
            if (!tp.jumped_interactive) {
                c = (tp.index + 1) % lone_dec.size();
                if (c == 0) ro = false;
            }
        }
        require(norm_steps >= 4 && max_inter <= engine::kMaxInteractivePrefillStreak,
                "lone ready decoder progresses strictly within <= 4 interactive prefill turns");
    }

    // 4. Throttled Normal prefill alongside a ready Normal decoder never resets inter_streak.
    for (const bool inter_first : {false, true}) {
        const std::vector<engine::ActiveTurnView> views =
            inter_first
                ? std::vector<engine::ActiveTurnView>{
                      {RequestPriority::Interactive, true, true},
                      {RequestPriority::Normal, true, true},
                      {RequestPriority::Normal, false, true},
                  }
                : std::vector<engine::ActiveTurnView>{
                      {RequestPriority::Normal, true, true},
                      {RequestPriority::Normal, false, true},
                      {RequestPriority::Interactive, true, true},
                  };
        std::size_t c = 0, is = 0, st = 0, inter_between = 0, max_inter = 0, dec_steps = 0;
        for (int iter = 0; iter < 40; ++iter) {
            const auto tp    = engine::select_turn(views, c, is, st);
            is               = tp.next_inter_start;
            const bool is_ip = views[tp.index].priority == RequestPriority::Interactive &&
                               views[tp.index].prefill;
            const bool is_np = views[tp.index].priority == RequestPriority::Normal &&
                               views[tp.index].prefill;
            const bool took  = !is_np;
            if (is_ip && took) max_inter = std::max(max_inter, ++inter_between);
            else if (!is_ip && took) { ++dec_steps; inter_between = 0; }
            st = engine::next_inter_streak(st, is_ip, took, !views[tp.index].prefill, true, true);
            if (!tp.jumped_interactive) c = (tp.index + 1) % views.size();
        }
        require(dec_steps >= 4 && max_inter <= engine::kMaxInteractivePrefillStreak,
                "throttled normal prefill never resets inter_streak or delays lone decoder");
    }

    // 4b. A successful Normal prefill step ALSO never resets inter_streak while a ready decoder
    // waits (prevents I I I I N_prefill I I I I D = 8 Interactive prefills before decode), and a
    // skipped Interactive prefill with no decoder resets inter_streak to 0.
    for (const bool batching : {false, true}) {
        const std::vector<engine::ActiveTurnView> views = {
            {RequestPriority::Interactive, true, true},
            {RequestPriority::Normal, true, true},
            {RequestPriority::Normal, false, true},
        };
        std::size_t c = 0, is = 0, st = 0, inter_between = 0, max_inter = 0, dec_steps = 0, norm_pref = 0;
        bool ro = false;
        for (int iter = 0; iter < 50; ++iter) {
            const auto tp = engine::select_turn(views, c, is, st);
            if (batching && c == 0 && !ro && !tp.jumped_interactive) {
                ro = true;  // 1 decoder -> batch_round returns false
                continue;
            }
            if (batching && !tp.jumped_interactive && tp.index < c) {
                c = 0; ro = false;
                continue;
            }
            is               = tp.next_inter_start;
            const bool is_ip = views[tp.index].priority == RequestPriority::Interactive &&
                               views[tp.index].prefill;
            const bool is_dec = !views[tp.index].prefill;
            if (is_ip) max_inter = std::max(max_inter, ++inter_between);
            else if (is_dec) { ++dec_steps; inter_between = 0; }
            else { ++norm_pref; }
            st = engine::next_inter_streak(st, is_ip, true, is_dec, true, true);
            if (!tp.jumped_interactive) {
                c = (tp.index + 1) % views.size();
                if (c == 0) ro = false;
            }
        }
        require(dec_steps >= 4 && norm_pref >= 4 &&
                    max_inter <= engine::kMaxInteractivePrefillStreak,
                "successful normal prefill never delays ready decoder past <= 4 interactive turns");
    }
    require(engine::next_inter_streak(4, /*ran_inter_prefill=*/true, /*took_step=*/false,
                                      /*ran_decode=*/false, /*other_active=*/true,
                                      /*any_decoding=*/false) == 0,
            "skipped interactive prefill without decoder resets inter_streak to 0");

    // 4c. Multi-decoder batching fairness: 2 decoders + 1 long 60-chunk Interactive prefill across
    // all 3 slot orderings. Neither decoder freezes; both advance in lockstep via batch_round.
    for (const std::size_t inter_pos : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
        struct SimSlot {
            RequestPriority prio;
            bool prefill;
            int left;
            int steps = 0;
            std::uint64_t bround = 0;
        };
        std::vector<SimSlot> slots;
        for (std::size_t i = 0; i < 3; ++i) {
            if (i == inter_pos) slots.push_back({RequestPriority::Interactive, true, 60});
            else slots.push_back({RequestPriority::Normal, false, 100});
        }
        std::size_t c = 0, is = 0, st = 0;
        std::uint64_t rnd = 0;
        bool ro           = false;
        int iters         = 0;
        while (slots[inter_pos].left > 0 && iters < 400) {
            ++iters;
            std::vector<engine::ActiveTurnView> views;
            for (const auto& s : slots) views.push_back({s.prio, s.prefill, true});
            const auto tp = engine::select_turn(views, c, is, st);
            if (c == 0 && !ro && !tp.jumped_interactive) {
                ++rnd;
                ro = true;
                int batched = 0;
                for (auto& s : slots) {
                    if (!s.prefill) { ++s.steps; s.bround = rnd; ++batched; }
                }
                if (batched >= 2) st = 0;
                continue;
            }
            if (!tp.jumped_interactive && tp.index < c) {
                c = 0; ro = false;
                continue;
            }
            if (!tp.jumped_interactive && slots[tp.index].bround == rnd) {
                c = (tp.index + 1) % slots.size();
                if (c == 0) ro = false;
                continue;
            }
            is        = tp.next_inter_start;
            auto& ar  = slots[tp.index];
            const bool is_ip = ar.prio == RequestPriority::Interactive && ar.prefill;
            if (ar.prefill) --ar.left;
            ++ar.steps;
            st = engine::next_inter_streak(st, is_ip, true, !ar.prefill, true, true);
            if (!tp.jumped_interactive) {
                c = (tp.index + 1) % slots.size();
                if (c == 0) ro = false;
            }
        }
        int min_d = 999, max_d = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (i == inter_pos) continue;
            min_d = std::min(min_d, slots[i].steps);
            max_d = std::max(max_d, slots[i].steps);
        }
        require(slots[inter_pos].left == 0 && min_d >= 10 && (max_d - min_d) <= 1,
                "batched multi-decoder round never freezes either decoder during long interactive prefill");
    }

    // 5. Livelock regression: 1 Normal prefill + 1 Interactive prefill, NO decoder, >8 Interactive
    // turns, both slot orders and both batching settings. Must complete all prefill chunks cleanly
    // with zero livelock and zero consecutive idle spins.
    for (const bool inter_first : {false, true}) {
        for (const bool batching : {false, true}) {
            struct SimReq {
                RequestPriority prio;
                int prefill_left;
                double prefill_s = 0.0;
                bool done() const { return prefill_left <= 0; }
            };
            std::vector<SimReq> reqs = inter_first
                                           ? std::vector<SimReq>{{RequestPriority::Interactive, 12},
                                                                 {RequestPriority::Normal, 6}}
                                           : std::vector<SimReq>{{RequestPriority::Normal, 6},
                                                                 {RequestPriority::Interactive, 12}};
            std::size_t c = 0, is = 0, st = 0;
            bool ro              = false;
            const SimReq* slast  = nullptr;
            double now_s         = 0.0;
            double prefill_open  = 0.0;
            int idle_skips       = 0;
            int max_idle_skips   = 0;
            int iters            = 0;
            constexpr int kLimit = 200;
            while (!reqs.empty() && iters < kLimit) {
                ++iters;
                if (c >= reqs.size()) { c = 0; ro = false; }
                std::vector<engine::ActiveTurnView> views;
                bool inter_act = false;
                for (const auto& r : reqs) {
                    if (r.prio == RequestPriority::Interactive) inter_act = true;
                    views.push_back({r.prio, true, true});
                }
                const auto tp = engine::select_turn(views, c, is, st);
                if (batching && c == 0 && !ro && !tp.jumped_interactive && tp.index == c) {
                    ro = true;  // 0 decoders -> batch_round returns false
                    continue;
                }
                is              = tp.next_inter_start;
                auto& ar        = reqs[tp.index];
                const bool oth  = reqs.size() > 1;
                const bool isip = ar.prio == RequestPriority::Interactive;
                const auto pol  = engine::effective_prefill_policy(ar.prio, inter_act, 1.0, 0.5);
                const bool sh   = pol.share < 1.0 && oth && ar.prefill_s >= pol.burst_s;
                bool shared_oth = false;
                for (const auto& o : reqs) {
                    if (&o != &ar && engine::is_competing_shared_prefill(
                                         o.prio, true, true, false, o.prefill_s, pol.burst_s)) {
                        shared_oth = true;
                    }
                }
                bool took = false;
                if (!sh) {
                    took = true;
                    --ar.prefill_left;
                    ar.prefill_s += 0.04;
                    now_s += 0.04;
                } else if ((now_s >= prefill_open || !inter_act) && (&ar != slast || !shared_oth)) {
                    slast        = &ar;
                    took         = true;
                    --ar.prefill_left;
                    ar.prefill_s += 0.04;
                    now_s += 0.04;
                    prefill_open = now_s + 0.04 * ((1.0 - pol.share) / pol.share);
                }
                if (took) idle_skips = 0;
                else max_idle_skips = std::max(max_idle_skips, ++idle_skips);
                st = engine::next_inter_streak(st, isip, took, /*ran_decode=*/false, oth,
                                               /*any_decoding=*/false);
                if (ar.done()) {
                    if (slast == &ar) slast = nullptr;
                    reqs.erase(reqs.begin() + static_cast<std::ptrdiff_t>(tp.index));
                    if (tp.index < c && c > 0) --c;
                    if (tp.index < is && is > 0) --is;
                    if (reqs.empty() || c >= reqs.size()) { c = 0; ro = false; }
                } else if (!tp.jumped_interactive) {
                    c = (tp.index + 1) % reqs.size();
                    if (c == 0) ro = false;
                }
            }
            require(reqs.empty() && iters < kLimit && max_idle_skips <= 1,
                    "1 Normal + 1 Interactive prefill with no decoder completes cleanly without livelock");
        }
    }
    std::cout << "  turn fairness & prefill livelock freedom ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_interactive_fast_lane]\n";
    test_wire_priority_and_cli();
    test_queue_admission_and_slot_partition();
    test_turn_fairness_and_prefill_livelock_freedom();
    std::cout << "PASS\n";
    return 0;
}
