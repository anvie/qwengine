// Single-sequence K8V8. Append writes the canonical mapped host planes. No lossy conversion.
// A shared GPU arena contains a full layer at logical offsets and a private per-layer
// direct-mapped cache after it (addressed separately). All dependencies are stream ordered.
namespace {
__device__ void copy_block(QsaKvCache src, QsaKvCache dst, int b, int slot, int lane) {
    for (int h=0; h<2; ++h) {
        const int i = (b/16*2+h)*64 + b%16*4;
        const int j = (slot/16*2+h)*64 + slot%16*4;
        for (int x=lane; x<64; x+=32) {
            static_cast<int4*>(dst.k)[j*16+x] = static_cast<int4*>(src.k)[i*16+x];
            static_cast<int4*>(dst.v)[j*16+x] = static_cast<int4*>(src.v)[i*16+x];
        }
        if (!lane) {
            static_cast<int2*>(dst.k_scale)[j/4] = static_cast<int2*>(src.k_scale)[i/4];
            static_cast<int2*>(dst.v_scale)[j/4] = static_cast<int2*>(src.v_scale)[i/4];
        }
    }
}
// Large prefill: gather every block in the causal prefix once, including incomplete tail.
__global__ void stage_prefix(QsaKvCache src, QsaKvCache dst, const int* pos, int n) {
    int b = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (b<=pos[n-1]/4) copy_block(src,dst,b,b,threadIdx.x%32);
}
// Verification can rewrite earlier positions. Invalidate slots touched by the append,
// including partially accepted blocks. Prefill also clears stale cache entries.
__global__ void invalidate(int* tags, int slots, const int* pos, int n) {
    int i = threadIdx.x;
    if (i<n) tags[(pos[i]/4)%slots] = -1;
}
__global__ void plan_blocks(int* owners, const int* tags, int slots, const int* pos,
                            const int* sel, const int* counts, int* used) {
    int t=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    auto list=make_key_list(pos[t],counts[t]);
    if (i*4>=list.keys) return;
    int b=list.position(sel+t*qsa::kTopBlocks,i*4)/4;
    int s=b%slots;
    atomicExch(used+b,1);
    // Prefer existing hit over a colliding miss. Otherwise first claimant owns slot.
    if (tags[s]==b) atomicExch(owners+s,b);
    else atomicCAS(owners+s,-1,b);
}
__global__ void gather_blocks(QsaKvCache src, QsaKvCache dst, QsaKvCache pool,
                              const int* pos, const int* sel, const int* counts) {
    int t=blockIdx.y, i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    auto list=make_key_list(pos[t],counts[t]);
    if (i*4>=list.keys) return;
    int b=list.position(sel+t*qsa::kTopBlocks,i*4)/4;
    int s=b%src.slots;
    int take=lane==0 ? atomicExch(src.used+b,0) : 0;
    if (!__shfl_sync(0xffffffff,take,0)) return;
    bool resident=src.owners[s]==b;
    if (resident) {
        if (src.tags[s]!=b) {
            copy_block(src,pool,b,s,lane);
            __syncwarp();
            if (!lane) src.tags[s]=b;
        }
    } else copy_block(src,dst,b,b,lane);
    if (!lane) src.route[b]=resident ? s : -1;
}
}
