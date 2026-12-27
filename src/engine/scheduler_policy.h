#pragma once

#include <qwengine/types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace qwengine::engine {

// Pure scheduling rules for interactive fast-lane admission, slot partitioning,
// turn selection, and prefill throttling. Kept free of CUDA dependencies so
// host unit tests can exercise every scheduling edge deterministically.

inline constexpr std::size_t kMaxInteractivePrefillStreak = 4;

[[nodiscard]] inline std::size_t
reserved_interactive_slots(std::size_t slot_count, std::size_t max_active,
                           std::uint32_t interactive_slots) noexcept {
    if (max_active <= 1 || slot_count <= 1 || interactive_slots == 0) return 0;
    return std::min<std::size_t>(
        {static_cast<std::size_t>(interactive_slots), max_active - 1, slot_count - 1});
}

// Interactive requests jump ahead of queued Normal requests while preserving FIFO
// order within each priority class.
[[nodiscard]] inline std::size_t
queue_insert_index(std::span<const RequestPriority> queue, RequestPriority prio) noexcept {
    if (prio != RequestPriority::Interactive) return queue.size();
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (queue[i] != RequestPriority::Interactive) return i;
    }
    return queue.size();
}

struct SlotAvailability {
    std::size_t active_normal       = 0;
    std::size_t active_interactive  = 0;
    std::size_t max_active          = 1;
    std::uint32_t interactive_slots = 0;
    // Actual idle slot counts: idle_normal_slots counts !busy slots in [0, N - R);
    // idle_total_slots counts !busy slots across [0, N).
    std::size_t idle_normal_slots   = 0;
    std::size_t idle_total_slots    = 0;
};

[[nodiscard]] inline bool
can_admit_priority(RequestPriority prio, const SlotAvailability& avail) noexcept {
    const std::size_t total = avail.active_normal + avail.active_interactive;
    if (total >= avail.max_active || avail.idle_total_slots == 0) return false;
    if (prio == RequestPriority::Interactive) return true;
    if (avail.idle_normal_slots == 0) return false;
    const std::size_t reserved =
        (avail.max_active > 1 && avail.interactive_slots > 0)
            ? std::min<std::size_t>(static_cast<std::size_t>(avail.interactive_slots),
                                    avail.max_active - 1)
            : 0;
    return avail.active_normal < (avail.max_active - reserved);
}

// Selects the next admittable queue index: prefers the earliest Interactive entry
// when slots remain, otherwise the earliest Normal entry within both the normal active
// cap and actual idle normal-partition slot availability.
[[nodiscard]] inline std::optional<std::size_t>
find_next_admittable_index(std::span<const RequestPriority> queue,
                           const SlotAvailability& avail) noexcept {
    if (avail.active_normal + avail.active_interactive >= avail.max_active ||
        avail.idle_total_slots == 0) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (queue[i] == RequestPriority::Interactive && can_admit_priority(queue[i], avail)) {
            return i;
        }
    }
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (can_admit_priority(queue[i], avail)) {
            return i;
        }
    }
    return std::nullopt;
}

struct SlotCandidate {
    std::int32_t slot       = 0;
    bool busy               = false;
    bool empty              = true;
    std::int32_t live_reuse = 0;
    std::uint64_t last_use  = 0;
};

// Partitions sequence slots into normal [0, N-R) and reserved interactive [N-R, N).
// Normal requests never enter or evict reserved interactive slots. Interactive requests
// prefer reserved interactive slots (preserving long normal KV caches) and may spill
// into an idle normal slot only if every reserved slot is busy.
[[nodiscard]] inline std::int32_t
select_slot_from_candidates(std::span<const SlotCandidate> slots, RequestPriority prio,
                            std::uint32_t interactive_slots) noexcept {
    if (slots.empty()) return -1;
    const std::size_t n = slots.size();
    const std::size_t r =
        (n > 1 && interactive_slots > 0)
            ? std::min<std::size_t>(static_cast<std::size_t>(interactive_slots), n - 1)
            : 0;
    const std::size_t normal_end = n - r;

    const auto pick_range = [&](std::size_t lo, std::size_t hi) -> std::int32_t {
        std::int32_t chosen    = -1;
        std::int32_t best_live = 0;
        for (std::size_t i = lo; i < hi; ++i) {
            const auto& c = slots[i];
            if (!c.busy && c.live_reuse > best_live) {
                best_live = c.live_reuse;
                chosen    = c.slot;
            }
        }
        if (chosen >= 0) return chosen;
        for (std::size_t i = lo; i < hi; ++i) {
            if (!slots[i].busy && slots[i].empty) return slots[i].slot;
        }
        std::uint64_t oldest = 0;
        for (std::size_t i = lo; i < hi; ++i) {
            const auto& c = slots[i];
            if (c.busy) continue;
            if (chosen < 0 || c.last_use < oldest) {
                oldest = c.last_use;
                chosen = c.slot;
            }
        }
        return chosen;
    };

    if (prio == RequestPriority::Normal) {
        return pick_range(0, normal_end);
    }
    if (r > 0) {
        const std::int32_t reserved_pick = pick_range(normal_end, n);
        if (reserved_pick >= 0) return reserved_pick;
    }
    return pick_range(0, normal_end);
}

struct ActiveTurnView {
    RequestPriority priority = RequestPriority::Normal;
    bool prefill             = false;
    bool runnable            = true;
};

struct TurnPick {
    std::size_t index            = 0;
    bool jumped_interactive      = false;
    std::size_t next_inter_start = 0;
};

// Selects the next active request to step:
// - Runs runnable Interactive prefills ahead of round-robin cursor (also avoiding an extra
//   normal prefill chunk after solo PrefillYield admits an Interactive newcomer at the back).
// - Round-robins Interactive prefills starting from inter_start so a long Interactive prefill
//   cannot starve a second short Interactive prefill.
// - Bounds consecutive Interactive prefill turns to kMaxInteractivePrefillStreak while any
//   other runnable work (decoders or normal prefills) is waiting, preventing decode starvation.
[[nodiscard]] inline TurnPick
select_turn(std::span<const ActiveTurnView> active, std::size_t cursor,
            std::size_t inter_start, std::size_t inter_streak) noexcept {
    if (active.empty()) return {};
    const std::size_t n   = active.size();
    const std::size_t cur = cursor % n;
    const auto is_inter_prefill = [](const ActiveTurnView& v) noexcept {
        return v.priority == RequestPriority::Interactive && v.prefill && v.runnable;
    };
    bool has_other_runnable = false;
    for (const auto& v : active) {
        if (v.runnable && !(v.priority == RequestPriority::Interactive && v.prefill)) {
            has_other_runnable = true;
            break;
        }
    }
    if (inter_streak < kMaxInteractivePrefillStreak || !has_other_runnable) {
        const std::size_t start = inter_start % n;
        for (std::size_t offset = 0; offset < n; ++offset) {
            const std::size_t idx = (start + offset) % n;
            if (is_inter_prefill(active[idx])) {
                return TurnPick{
                    .index              = idx,
                    .jumped_interactive = (idx != cur),
                    .next_inter_start   = (idx + 1) % n,
                };
            }
        }
    } else if (is_inter_prefill(active[cur])) {
        // Streak reached and cursor itself points at an Interactive prefill: hand this turn to
        // the next runnable non-interactive-prefill entry so decoders/normal work make progress.
        for (std::size_t offset = 1; offset < n; ++offset) {
            const std::size_t idx = (cur + offset) % n;
            if (active[idx].runnable && !is_inter_prefill(active[idx])) {
                return TurnPick{
                    .index              = idx,
                    .jumped_interactive = false,
                    .next_inter_start   = inter_start % n,
                };
            }
        }
    }
    return TurnPick{
        .index              = cur,
        .jumped_interactive = false,
        .next_inter_start   = inter_start % n,
    };
}

// Updates consecutive Interactive prefill streak strictly on actual forward progress:
// - An executed Interactive prefill turn increments the streak while competing requests exist.
// - An executed Decode step (or executed batched decode round) always resets the streak to 0.
// - An executed Normal prefill step resets the streak to 0 only when no decoder is waiting
//   (!any_decoding); if a decoder is ready, the streak stays intact so the decoder runs next
//   within <= kMaxInteractivePrefillStreak Interactive prefills instead of waiting another cycle.
// - Any skipped turn (!took_step) resets to 0 when !any_decoding (preventing prefill livelock)
//   and preserves current_streak when any_decoding (so ready decoders still run next).
[[nodiscard]] inline std::size_t
next_inter_streak(std::size_t current_streak, bool ran_inter_prefill, bool took_step,
                  bool ran_decode, bool other_active, bool any_decoding) noexcept {
    if (!took_step) {
        return !any_decoding ? 0 : current_streak;
    }
    if (ran_inter_prefill) return other_active ? (current_streak + 1) : 0;
    if (ran_decode) return 0;
    return any_decoding ? current_streak : 0;
}

// Whether another active request counts as a competing burst-spent Normal prefill for
// shared_last round-robin gating. Interactive prefills are excluded so a Normal prefill
// never yields its turn to an Interactive prefill that uses a separate turn-selection path.
[[nodiscard]] inline bool
is_competing_shared_prefill(RequestPriority other_priority, bool other_prefill, bool runnable,
                            bool cancelled, double prefill_seconds, double burst_s) noexcept {
    return other_priority != RequestPriority::Interactive && other_prefill && runnable &&
           !cancelled && prefill_seconds >= burst_s;
}

struct PrefillPolicy {
    double share   = 1.0;
    double burst_s = 0.5;
};

// Interactive prefills are never throttled. While any Interactive request is active, Normal
// prefills immediately yield at least 75% of GPU time (share <= 0.25, burst = 0) even when
// --prefill-share was left at 1.0.
[[nodiscard]] inline PrefillPolicy
effective_prefill_policy(RequestPriority prio, bool interactive_active, double base_share,
                         double base_burst_s) noexcept {
    if (prio == RequestPriority::Interactive) {
        return PrefillPolicy{.share = 1.0, .burst_s = base_burst_s};
    }
    if (interactive_active) {
        return PrefillPolicy{.share = std::min(base_share, 0.25), .burst_s = 0.0};
    }
    return PrefillPolicy{.share = base_share, .burst_s = base_burst_s};
}

}  // namespace qwengine::engine
