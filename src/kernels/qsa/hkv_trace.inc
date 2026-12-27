// Single-stream diagnostic only. Allocate once before graph capture, live until exit.
static int* trace_pool = nullptr;
constexpr int trace_stride = 2048*(2+qsa::kTopBlocks);
void prepare_hkv_trace() {
    if (std::getenv("HKV_TRACE") && !trace_pool)
        CUDA_CHECK(cudaMallocHost(&trace_pool, sizeof(int)*16*trace_stride));
}
namespace {
struct TraceSlot {
    int layer, n;
    int* data;
};
void CUDART_CB save_selection(void* ptr) {
    const auto& slot = *static_cast<TraceSlot*>(ptr);
    static auto file = std::fopen(std::getenv("HKV_TRACE"), "wb");
    if (!file) std::abort();
    const int header[] = {slot.layer, slot.n};
    if (std::fwrite(header, sizeof(int), 2, file) != 2 ||
        std::fwrite(slot.data, sizeof(int)*slot.n*(2+qsa::kTopBlocks), 1, file) != 1 ||
        std::fflush(file)) std::abort();
}
void trace_selection(void* key, const int* pos, const int* counts, const int* ids, int n, cudaStream_t s) {
    // One staging area per layer. Only run on isolated sequential requests, chunk <=2048.
    static void* keys[16]{};
    static TraceSlot slots[16][2049]{};
    static int* buffer[16]{};
    int l = 0;
    while (l < 16 && keys[l] && keys[l] != key) ++l;
    if (l == 16 || n > 2048) std::abort();
    keys[l] = key;
    if (!trace_pool) std::abort();
    buffer[l] = trace_pool + l*trace_stride;
    auto& slot = slots[l][n];
    if (!slot.data) slot = {l,n,buffer[l]};
    CUDA_CHECK(cudaMemcpyAsync(slot.data, pos, sizeof(int)*n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(slot.data+n, counts, sizeof(int)*n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(slot.data+2*n, ids, sizeof(int)*n*qsa::kTopBlocks, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaLaunchHostFunc(s, save_selection, &slot));
}
}
