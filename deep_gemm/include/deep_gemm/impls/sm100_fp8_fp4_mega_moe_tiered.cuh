// Modified for Derpseek (2026): expert rows read from host memory, the host-row scheduling lane and
// bounded diagnostic waits. DeepGEMM (MIT, LICENSE.DeepGEMM) with ds41's changes (MIT, engine/LICENSE.ds41).
// MegaMoE all-token L1 head; production scheduler and v11 combine contract.
#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe_tiered.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

// W6 peer3 finish fold (tools/megamoe_p3fold_patch.py): the peer tier v3 protocol pieces the combine needs, the same
// instructions as peer3_gb300.cuh (wait_done, add_bf16x8); offsets come from the control block, not constants here.
namespace w6p3 {
constexpr uint32_t kCtlWords = 32;           // 128 bytes of l2_empty_count entries
constexpr uint32_t kCtlHas = 64;             // byte offset of has[64]
struct GbStats {                             // = peer3::GbStats
    unsigned long long calls, waited, wait_ns, timeouts;
    unsigned long long hist[16];
    unsigned long long last_wait_ns, last_tag;
};
struct Ctl {
    unsigned long long seg, state, stats, max_spins;
    uint32_t off_done, off_rec, off_out, hint;
    uint32_t pad1[4];
    int8_t has[64];
};
static_assert(sizeof(Ctl) == kCtlWords * 4, "fold control block is 128 bytes");
// v11 (combine-in-seam): fold control + 256 B; the block's 512-B l2_empty_count tail holds both
struct C11 {
    uint32_t skip_combine, magic;
    unsigned long long slot_base, slot_stride, token_stride;
    // dsv41 R1: ready = the W4 router's gpu-scope release after its outputs (RouterParams::mega_ready); flag_mode = 1
    // (set once by the host, fastpath_megamoe.c11_ready) makes decode-sized calls (one rank, <= 16 tokens) spin on it
    // instead of waiting for the router grid's completion; SM 0 clears ready at the end; r1_fallbacks counts spins
    // that timed out into griddepcontrol.wait (a call whose producer did not release: correct, slower)
    uint32_t ready, flag_mode, r1_fallbacks;
};
constexpr uint32_t kC11Offset = 256;
constexpr uint32_t kC11Magic = 0x31314336u;  // "6C11"
__device__ __forceinline__ uint32_t ld_volatile_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// dsv41 R1: the dependency wait of a decode-sized call, collective over the CTA's waiting threads (nwait, a multiple of
// 32; named barrier 15, unused by this kernel's own barriers 0-2). flag: ONE poller per CTA (dispatch warp 0, lane 0)
// spins with backoff (acquire, gpu scope) on the router's ready word, so ~150 CTAs poll one L2 line, not every warp;
// the reduce-barrier orders the poller's acquire before every waiting thread's later loads and tells all of them
// whether the spin timed out, then fence.proxy.async orders it before their TMA reads of the router's staged
// activations. A spin past kR1BoundNs falls back to griddepcontrol.wait (always correct: the router grid's completion
// covers everything it wrote), counted in r1_fallbacks.
constexpr uint64_t kR1BoundNs = 2000000ull;  // 2 ms
constexpr uint32_t kR1BarrierIdx = 15;
__device__ __forceinline__ void dep_wait(C11* c11, const bool flag, const uint32_t nwait, const bool poller) {
    if (flag) {
        uint32_t fail = 0u;
        if (poller) {
            const uint64_t t0 = globaltimer();
            while (ld_acquire_gpu_u32(&c11->ready) == 0u) {
                if (globaltimer() - t0 > kR1BoundNs) { fail = 1u; atomicAdd(&c11->r1_fallbacks, 1u); break; }
                __nanosleep(200);
            }
        }
        uint32_t any_fail;
        asm volatile("{\n .reg .pred p, q;\n setp.ne.u32 p, %1, 0;\n barrier.cta.red.or.pred q, 15, %2, p;\n"
                     " selp.u32 %0, 1, 0, q;\n}" : "=r"(any_fail) : "r"(fail), "r"(nwait) : "memory");  // barrier 15
        if (any_fail == 0u) {
            asm volatile("fence.proxy.async.global;" ::: "memory");
            return;
        }
    }
    cudaGridDependencySynchronize();
}
__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const void* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t ld_volatile_u64(const void* p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_volatile_v2(const void* p) {
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint64_t ld_volatile_shared_u64(const void* p) {
    return *reinterpret_cast<const volatile uint64_t*>(p);
}
__device__ __forceinline__ int ld_volatile_s8(const void* p) {
    int v;
    asm volatile("ld.volatile.global.s8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// The call's tag: token record 0's word0, published by the call's send before MegaMoE (release, sys)
__device__ __forceinline__ uint32_t call_tag(const char* seg, const Ctl* c) {
    return static_cast<uint32_t>(ld_volatile_u64(seg + c->off_rec) >> 48);
}
// peer3::wait_done (one thread): acquire-poll the done word until it carries `tag`, up to max_spins polls
__device__ __forceinline__ bool wait_done(const char* seg, const Ctl* c, uint32_t tag, GbStats* stats) {
    const uint64_t t0 = globaltimer();
    const long long max_spins = static_cast<long long>(c->max_spins);
    long long spins = 0;
    uint64_t done = ld_acquire_sys_u64(seg + c->off_done);
    while (done != tag and spins < max_spins) {
        done = ld_acquire_sys_u64(seg + c->off_done);
        ++ spins;
    }
    const bool ok = done == tag;
    if (stats != nullptr) {
        const uint64_t ns = globaltimer() - t0;
        atomicAdd(&stats->calls, 1ull);
        atomicAdd(&stats->wait_ns, ns);
        if (not ok) atomicAdd(&stats->timeouts, 1ull);
        int b = 0;
        for (uint64_t us = ns / 1000; us > 0 and b < 15; us >>= 1) ++ b;
        atomicAdd(&stats->hist[b], 1ull);
        stats->last_wait_ns = ns;
        stats->last_tag = tag;
    }
#ifndef DS41_P3_TIMEOUT_DROP  // C0a (dsv41-engine): a missing RTX ack is fatal, never a silently dropped cold row
    if (not ok) {
#ifdef DS41_P3_TRAP_PRINTF  // C0a: the message costs the hot kernels a printf frame, so it is opt-in
        printf("peer3 fold: no RTX ack for tag %u after %lld polls (sidecar dead?); trapping\n", tag, spins);
#endif
        __trap();
    }
#endif
    return ok;
}
__device__ __forceinline__ uint32_t next_counter(uint32_t c) { return c >= 15 ? 1 : c + 1; }
// y = bf16(float(y) + float(o)) per bf16 pair (peer3::add_bf16x8 on 4 channels)
__device__ __forceinline__ uint2 add_bf16x4(uint2 y, const uint2 o) {
    const uint32_t yw[2] = {y.x, y.y}, ow[2] = {o.x, o.y};
    uint32_t r[2];
    #pragma unroll
    for (int j = 0; j < 2; ++ j) {
        const float y0 = __uint_as_float(yw[j] << 16) + __uint_as_float(ow[j] << 16);
        const float y1 = __uint_as_float(yw[j] & 0xFFFF0000u) + __uint_as_float(ow[j] & 0xFFFF0000u);
        const __nv_bfloat162 v = __floats2bfloat162_rn(y0, y1);
        r[j] = *reinterpret_cast<const uint32_t*>(&v);
    }
    return make_uint2(r[0], r[1]);
}
}  // namespace w6p3

// dsv41 S82: valid-row token loads. A prefill-sized task's token box is the whole LOAD_BLOCK_M rows even when the MMA reads
// align16(valid_m) / 2 of them per CTA. Each CTA's load warp clones the two token tensor maps once per launch, one clone
// per 8-row box size (tensormap.replace on these per-CTA global slots), and a partial task loads through the clone of its
// row count. The values the MMA reads are unchanged (bitwise); only unread rows stop moving.
namespace dsv41_trim {
constexpr uint32_t kMaxSMs = 160, kMaxVariants = 16;
__device__ __align__(128) cute::TmaDescriptor desc[kMaxSMs * 2 * kMaxVariants];
}  // namespace dsv41_trim

// Derpseek exact Grace tier: the routed experts at local index < num_host_rows keep their transformed weights and SF in
// pinned host memory, read over NVLink-C2C; HBM rows follow them (row idx >= num_host_rows is HBM row idx - num_host_rows).
// Host rows come first because the scheduler claims tasks in expert order: their slow tiles start first and overlap the
// HBM experts' work instead of trailing it. The control block rides in the `cumulative_local_expert_recv_stats`
// argument (int32 words): [0] kMagic, [1] num_host_rows, [2..9] four host base addresses as uint64 (L1 weights, L1 SF,
// [16..16 + kNumExperts) cumulative tokens per row (the stats the argument normally carries),
// L2 weights, L2 SF; each region holds the host rows in the launcher tensors' layout). Each CTA's weight-load warp clones
// the launcher's four routed maps once per launch into its slots below and replaces their global address with the host
// bases; a host-row tile loads through a clone at its own index, an HBM-row tile through the launcher map at
// (idx - num_host_rows). The launcher tensors start at the HBM rows and claim every row. Without the magic: stock.
// Derpseek diagnostics: a pipeline dependency spin that lasts DRP_SPIN_NS (scheduler/mega_moe.cuh) prints what it
// waits for and traps
#define DRP_SPIN(cond, ...)                                                                     \
    do {                                                                                        \
        uint64_t drp_t0_ = 0;                                                                   \
        while (cond) {                                                                          \
            if (drp_t0_ == 0) drp_t0_ = sched::tiered::drp_now();                                       \
            else if (sched::tiered::drp_now() - drp_t0_ > DRP_SPIN_NS) { printf(__VA_ARGS__); asm volatile("trap;"); } \
        }                                                                                       \
    } while (0)

namespace derpseek_host {
constexpr uint32_t kMaxSMs = 160;
constexpr int kMagic = 0x53505244;         // "DRPS" (static host-first rows)
constexpr int kMagicIndir = 0x49505244;    // "DRPI" (dynamic slot-map indirection + epoch RCU)
constexpr int kMagicCsf = 0x43535244;      // "DRSC" (static host-first + inline 1-bit CSF scales)
constexpr int kMagicIndirCsf = 0x43495244; // "DRIC" (dynamic slot-map indirection + inline 1-bit CSF scales)
constexpr int kMagicHbmCsf = 0x48435244;   // "DRCH" (all-HBM + inline 1-bit CSF scales)
struct alignas(64) CsfLayerDescriptor {
    const uint8_t*  l1_packets;   // [E * (L1_N/128), 272 + (L1_K/128)*64] 16B-aligned per-N-tile packets
    const uint32_t* l1_overflow;  // 16B-aligned overflow exception records for tiles with >64 exceptions
    const uint8_t*  l2_packets;   // [E * (L2_N/128), 272 + (L2_K/128)*64] 16B-aligned per-N-tile packets
    const uint32_t* l2_overflow;  // 16B-aligned overflow exception records for tiles with >64 exceptions
    uint64_t reserved[4];
};
__device__ __noinline__ uint32_t csf_patch_exceptions_slow(
    uint8_t* sfb_u8,
    const uint32_t* smem_inline,
    const uint32_t* smem_ovf,
    const uint32_t* gmem_ovf,
    uint32_t exc_pos,
    uint32_t exc_count,
    uint32_t k_block_idx,
    uint32_t lane) {
    uint32_t mask = 0u;
    do {
        const uint32_t idx = exc_pos + lane;
        uint32_t rec = 0xFF000000u;
        if (idx < exc_count) {
            if (idx < 64u) {
                rec = smem_inline[idx];
            } else if (idx < 320u) {
                rec = smem_ovf[idx - 64u];
            } else {
                rec = gmem_ovf[idx - 64u];
            }
        }
        const bool hit = ((rec >> 24) == k_block_idx);
        mask = __ballot_sync(0xffffffffu, hit);
        if (hit) {
            sfb_u8[rec & 0x1FFu] = static_cast<uint8_t>((rec >> 16) & 0xFFu);
        }
        exc_pos += __popc(mask);
    } while (mask == 0xffffffffu);
    return exc_pos;
}
__device__ __align__(128) cute::TmaDescriptor desc[kMaxSMs * 4];
}  // namespace derpseek_host

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    float kActivationAlpha,
    float kActivationBeta,
    bool kFastMath,
    typename weight_dtype_t,
    bool kSharedFirst = false,
    bool kUseCsfScales = false,
    bool kIsGated = true,
    bool kWithPostExpertNorm = false,
    bool kTiledWeights = false,
    bool kL1OnlySparse = false,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIsGated ? kIntermediateHidden * 2 : kIntermediateHidden,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::tiered::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_tiered_impl(void* y,
                            int* cumulative_local_expert_recv_stats,
                            const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
                            const float* post_expert_norm_weight,
                            const float post_norm_eps,
                            uint16_t* sparse_act_idx = nullptr,
                            int32_t* sparse_act_cnt = nullptr,
                            nv_bfloat16* sparse_act_val = nullptr,
                            int32_t* sparse_block_meta = nullptr,
                            int32_t* sparse_num_blocks = nullptr,
                            int32_t* sparse_tile_done = nullptr,
                            int32_t* sparse_ready_chunks = nullptr,
                            int32_t* sparse_ready_chunk_tail = nullptr,
                            int32_t* sparse_published_blocks = nullptr) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        if constexpr (not kUseCsfScales)
            cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        if constexpr (not kUseCsfScales)
            cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
    }

    // Derpseek exact Grace tier: the control block (see derpseek_host). With static kMagic/kMagicCsf, per-row token
    // counts go to words 16..; with dynamic kMagicIndir/kMagicIndirCsf, words 16.. hold the read-only snapshotted
    // active_slot_map[0..kNumExperts-1] (< 0 reads canonical HOST_NUMA row, >= 0 reads HBM pool slot) and uint64[6]
    // holds the layer_epoch pointer. With kUseCsfScales, uint64[2] (control words 4..5) holds CsfLayerDescriptor*.
    const int drp_magic = cumulative_local_expert_recv_stats != nullptr ? __ldg(cumulative_local_expert_recv_stats) : 0;
    const bool drp_indir = drp_magic == derpseek_host::kMagicIndir or drp_magic == derpseek_host::kMagicIndirCsf;
    const bool drp_static = drp_magic == derpseek_host::kMagic or drp_magic == derpseek_host::kMagicCsf;
    const bool drp_hbm_csf = drp_magic == derpseek_host::kMagicHbmCsf;
    const bool drp_host = drp_static or drp_indir;
    const uint32_t drp_num_host = drp_static ? static_cast<uint32_t>(__ldg(cumulative_local_expert_recv_stats + 1)) : 0u;
    int* const drp_recv_stats = (drp_indir or drp_hbm_csf) ? nullptr : (drp_host ? cumulative_local_expert_recv_stats + 16 : cumulative_local_expert_recv_stats);

    // Workspaces and Buffer
    const auto buffer = layout::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts,
        kWithPostExpertNorm
    );
    const auto workspace = buffer.workspace;

    using L2KBlockDependency = sched::tiered::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, kIsGated>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    // W6 peer3 finish fold control block (tools/megamoe_p3fold_patch.py; fastpath_megamoe.p3fold_ctl gives its address)
    DG_STATIC_ASSERT(kNumRingBlocks <= layout::MegaMoESignals::kNumMaxRingBlocks - 4 * w6p3::kCtlWords,
                     "fold control block overlaps the ring");
    w6p3::Ctl* const w6p3_ctl = reinterpret_cast<w6p3::Ctl*>(
        workspace.get_l2_empty_count_ptr(0) + (layout::MegaMoESignals::kNumMaxRingBlocks - 4 * w6p3::kCtlWords));
    w6p3::C11* const w6c11 = reinterpret_cast<w6p3::C11*>(reinterpret_cast<char*>(w6p3_ctl) + w6p3::kC11Offset);
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // Data types
    // NOTES: activations and shared weights are FP8 (e4m3); routed weights may be FP8 or FP4 (e2m1)
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    DG_STATIC_ASSERT(kIsWeightFP8 or cute::is_same_v<weight_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>, "Invalid routed weight type");

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_BLOCK_K = 128;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages: BLOCK_N/2 gated or BLOCK_N non-gated), BF16 output for L2 (no TMA, single stage)
    constexpr uint32_t L1_OUT_BLOCK_N = kIsGated ? (BLOCK_N / 2) : BLOCK_N;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M / 2; // float2

    constexpr uint32_t kCsfMaxKBlocks = (L1_SHAPE_K > L2_SHAPE_K ? L1_SHAPE_K : L2_SHAPE_K) / BLOCK_K;
    constexpr uint32_t kCsfInlineExc = 64u;
    constexpr uint32_t kCsfMaxPktBytes = 128u + kCsfMaxKBlocks * 64u + 16u + kCsfInlineExc * 4u;
    constexpr uint32_t kCsfMaxSmemOvf = 256u;

    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumBytesPerPull];
        union {
            alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / 128)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / 128)];
        float2 amax_reduction[kIsGated ? kNumEpilogueWarps : 1][kIsGated ? AMAX_REDUCTION_WARP_BUFFER_SIZE : 1];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        Barrier drp_slot_map_barrier;
        uint32_t tmem_ptr_in_smem;
        alignas(16) int32_t drp_slot_map[kNumExpertsPerRank];
        alignas(16) uint8_t smem_csf_pkt[kUseCsfScales ? kCsfMaxPktBytes : 1u];
        alignas(16) uint32_t smem_csf_ovf[kUseCsfScales ? kCsfMaxSmemOvf : 1u];
    };
    DG_STATIC_ASSERT(sizeof(SharedStorage) <= 232448, "Too much shared memory used");
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);
    // W6 peer3 fold done hint: [0..1] the epilogue's %gridid once it reaches the cleanup barrier, [2] seen
    uint32_t* const w6p3_smem = reinterpret_cast<uint32_t*>(shared_storage.dispatch_send_buffer[0]);

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::Buffer(
        pull_layout, kNumDispatchWarps, 1,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
            // dsv41 E1: at kNumExperts % 256 == 0 the fast-dispatch ready flag is outside the cleared counts (one of
            // two words, chosen per call below)
            if constexpr ((kNumExperts % 256) == 0) {
                reinterpret_cast<uint32_t*>(shared_storage.dispatch_send_buffer[kNumDispatchWarps - 1])[kNumBytesPerPull / 4 - 1] = 0u;
                reinterpret_cast<uint32_t*>(&shared_storage.smem_d)[sizeof(shared_storage.smem_d) / 4 - 1] = 0u;
            }
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
            shared_storage.drp_slot_map_barrier.init(1);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Early shared-weight issue: only B and the scheduling warp may start
    // before the predecessor completes. They access immutable descriptors and
    // CTA-local metadata. Activation, dispatch, epilogue and peer reads wait.
    // Enabled for M <= 32 when shared L1 fits ahead of any host-lane clusters and fd_ready does not alias smem_d.
    constexpr uint32_t kNumSharedL1Clusters = (L1_SHAPE_N * kNumSharedExperts) / BLOCK_N / 2;
    const auto get_drp_lane = [&]() {
        return drp_host ? cute::min(w6p3::ld_volatile_u32(cumulative_local_expert_recv_stats + 10), kNumSMs / 2 - 1) : 0u;
    };
    const bool early_shared_weights = kHasShared and kNumRanks == 1 and
        BLOCK_M == 16 and num_tokens <= 32 and
        ((kNumExpertsPerRank % 256 != 0) or num_tokens <= 16) and
        math::ceil_div(num_tokens, BLOCK_M) * kNumSharedL1Clusters <= (kNumSMs / 2 - get_drp_lane());
    // dsv41 R1: decode-sized calls whose producer is the W4 router (C11 flag_mode, set by the host) start on its ready
    // flag instead of its grid's completion (w6p3::dep_wait)
    const bool r1_flag = kNumRanks == 1 and num_tokens <= 32 and w6p3::ld_volatile_u32(&w6c11->flag_mode) == 1u;
    if (not early_shared_weights or
        (warp_idx != kNumDispatchWarps + 1 and warp_idx != kNumDispatchWarps + 3))
        w6p3::dep_wait(w6c11, r1_flag, kNumThreads - (early_shared_weights ? 64u : 0u),
                       warp_idx == 0 and ptx::get_lane_idx() == 0);

    // Double-buffered post-expert RMSNorm sum-of-squares selector, snapshotted once after dep_wait.
    uint32_t pn_buf = 0u;
    uint32_t pn_prev_dirty = 0u;
    if constexpr (kWithPostExpertNorm) {
        pn_buf = ptx::ld_volatile(workspace.get_post_norm_buf_idx_ptr()) & 1u;
        pn_prev_dirty = ptx::ld_volatile(workspace.get_post_norm_dirty_count_ptr(pn_buf ^ 1u));
    }

    // Task scheduler
    auto scheduler = sched::tiered::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks,
        kNumSharedExperts,
        kL1OnlySparse>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MEGAMOE_FAST_DISPATCH: single rank, decode-sized call (see tools/megamoe_fd_patch.py)
    // dsv41 E1: the ready flag sits in the count array's alignment padding when kNumExperts % 256 != 0 (ds41's h255).
    // At 256 (our h256) the array has none and DeepGEMM's host-side smem size has no spare word, so the flag borrows
    // a word that nothing writes before the scheduler has read it (fd_ready below).
    constexpr bool kFdPadFlag = (kNumExperts % 256) != 0;
    constexpr bool kFastDispatchPossible = kNumRanks == 1;
    const bool fast_dispatch = kFastDispatchPossible and num_tokens <= 64;
    // All-token head: reads shared_l1_acts directly without 1D TMA pull/scatter when the entire batch fits one BLOCK_M tile.
    const bool allt_head = kHasShared and fast_dispatch and
        ((BLOCK_M == 16 and num_tokens <= 16) or (BLOCK_M == 32 and num_tokens <= 32));
    const auto allt_slot = [&](const uint32_t token, const uint32_t expert) {
        uint32_t slot = kNumTopk;
        if (token < num_tokens) {
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++ k)
                if (buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token * kNumTopk + k] ==
                    static_cast<int64_t>(expert))
                    slot = k;
        }
        return slot;
    };
    uint32_t* const fd_counts = shared_storage.expert_token_count;
    // At 256: with the all-token head (T <= 16) the last word of the last dispatch send buffer, which only token pulls
    // write and those do not run then (the early shared-L1 task may be published before the scheduler's fetch, so the
    // epilogue's smem_d is not safe there); otherwise the last word of smem_d, which only the epilogue writes, and
    // only for tasks the scheduler publishes after its fetch (no early shared-L1 task above T = 16; the send buffers
    // hold pulls). The dispatch warps never spin on it (they did the counting), so a later epilogue write is harmless.
    const auto get_fd_ready = [&]() -> uint32_t* {
        return kFdPadFlag ? fd_counts + kNumExperts :  // alignment padding (cleared with the counts)
            allt_head ? reinterpret_cast<uint32_t*>(shared_storage.dispatch_send_buffer[kNumDispatchWarps - 1]) + kNumBytesPerPull / 4 - 1 :
                        reinterpret_cast<uint32_t*>(&shared_storage.smem_d) + sizeof(shared_storage.smem_d) / 4 - 1;
    };

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

    // Adjust registers
    // NOTES: more experts per rank will cost more schedulers' registers; 104 regs/thread for scheduler/MMA warps eliminates Warp-7 spills within 65536 regs/SM.
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? 48 : 88;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 104;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? 208 : 160;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 65536,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Early PDL trigger for pipelined L1 || sparse down_proj: all CTAs are already resident on their SMs
    // and past dep_wait, so dependent sparse down_proj CTAs can immediately launch onto remaining free SMs.
    if constexpr (kL1OnlySparse and not kIsGated) {
        if (sparse_ready_chunks != nullptr and thread_idx == 0) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
    }

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        // W6 peer3 fold: SM 0's cleanup waits and advances for armed calls (has[0] is reset only by that cleanup)
        const bool w6p3_armed_d = kNumRanks == 1 and w6p3_ctl->seg != 0 and w6p3::ld_volatile_s8(w6p3_ctl->has) != -1;
        const bool w6p3_armed_sm0 = w6p3_armed_d and sm_idx == 0;
        const bool w6p3_hint_d = w6p3_armed_d and w6p3_ctl->hint != 0;

        // DRPI: mirror active_slot_map[0..kNumExpertsPerRank-1] into CTA SMEM once (vectorized int4, L2-coherent).
        if (drp_indir) {
            const int32_t* const src = cumulative_local_expert_recv_stats + 16;
            if constexpr ((kNumExpertsPerRank % 4) == 0) {
                if ((reinterpret_cast<uintptr_t>(src) & 0xfu) == 0u) {
                    for (uint32_t i = thread_idx; i < kNumExpertsPerRank / 4; i += kNumDispatchThreads) {
                        int4 v;
                        asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                     : "l"(src + i * 4));
                        reinterpret_cast<int4*>(shared_storage.drp_slot_map)[i] = v;
                    }
                } else {
                    for (uint32_t i = thread_idx; i < kNumExpertsPerRank; i += kNumDispatchThreads) {
                        int32_t v;
                        asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(src + i));
                        shared_storage.drp_slot_map[i] = v;
                    }
                }
            } else {
                for (uint32_t i = thread_idx; i < kNumExpertsPerRank; i += kNumDispatchThreads) {
                    int32_t v;
                    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(src + i));
                    shared_storage.drp_slot_map[i] = v;
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (thread_idx == 0) {
                ptx::fence_acq_rel_cta();
                shared_storage.drp_slot_map_barrier.arrive();
            }
        }

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        if (fast_dispatch) {
            uint32_t* const fd_ready = get_fd_ready();
            scheduler.use_local_counts(fd_counts, fd_ready);
            // Every SM counts all the call's routes itself: no send-count atomics, grid syncs or barrier
            const int64_t* fd_topk = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
            for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumDispatchThreads) {
                const int64_t e = fd_topk[i];
                if (e >= 0)
                    atomicAdd_block(fd_counts + e, 1);
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (thread_idx == 0) {
                __threadfence_block();
                *reinterpret_cast<volatile uint32_t*>(fd_ready) = 1u;
            }
            // Combine readiness tags this launch's grid index, as the stock dispatch pushes it
            if (sm_idx == 0 and thread_idx < kNumRanks)
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        } else {
        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offset (~6.5 us)
        #pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.expert_token_count[i]);
            shared_storage.expert_token_count[i] = static_cast<uint32_t>(
                ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices (~2 us with 512 tokens)
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
        });

        // Grid sync
        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );

        // Write expert count
        if (sm_idx == 0) {
            // Push this launch's grid index to every peer for tagging combine readiness; +1 differs from a zeroed workspace
            DG_STATIC_ASSERT(kNumRanks <= kNumDispatchThreads, "Insufficient threads for the grid index push");
            if (thread_idx < kNumRanks)
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
            __syncwarp();

            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = expert_status & 0xffffffff;
                ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Barrier before pulling
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
            /* After the NVLink barrier, there is a grid sync */ true
        );
        }

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Wait token data arrival (dsv41 E1: under fast dispatch these warps did the counting, synced above)
        scheduler.fetch_expert_recv_count(fast_dispatch);

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        if (not allt_head)
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                const uint32_t fd_num = fast_dispatch ? scheduler.get_num_tokens(current_expert_idx) : 0u;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    // TODO: this is not coalesced
                    stored_rank_count[i] = j < kNumRanks ? (fast_dispatch ? fd_num :
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx))) : 0;
                }
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Read source token-topk index (written by remote dispatch via NVLink)
            uint32_t src_token_topk_idx;
            if (fast_dispatch) {
                // The (token_idx_in_expert)-th route of this expert in (token, slot) order
                const int64_t* fd_topk = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>();
                const uint32_t fd_n = num_tokens * kNumTopk;
                uint32_t fd_seen = 0;
                src_token_topk_idx = 0;
                for (uint32_t c = 0; c < fd_n; c += 32) {
                    const uint32_t i = c + lane_idx;
                    const bool hit = i < fd_n and fd_topk[i] == static_cast<int64_t>(current_expert_idx);
                    const uint32_t m = __ballot_sync(0xffffffffu, hit);
                    const uint32_t cnt = __popc(m);
                    if (token_idx_in_expert < fd_seen + cnt) {
                        src_token_topk_idx = c + (__fns(m, 0, static_cast<int>(token_idx_in_expert - fd_seen + 1)));
                        break;
                    }
                    fd_seen += cnt;
                }
            } else {
                src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            }
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");

            // TMA load token from remote rank and store into local
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                DRP_SPIN(ptx::ld_acq(empty_ptr) < l1_empty_count_target,
                         "DERPSEEK MegaMoE stuck: L1 ring slot empty wait, block %u pool block %u target %u have %u\n",
                         blockIdx.x, pool_block_idx, l1_empty_count_target, ptx::ld_acq(empty_ptr));
            }

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                    pull_buffer.get_base_ptr(), kNumBytesPerPull
                );
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++ i) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                        pull_mbarrier, kNumBytesPerPull
                    );
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                    i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                }
            }
            __syncwarp();

            // Load the weight first, so that its remote latency overlaps with the SF copy below
            const auto weight = *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                current_rank_in_expert_idx);

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            constexpr uint32_t kNumSFUint32 = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;

                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                // Complete last chunk's store
                issue_and_wait_pull_store(kNumChunks - 1);
                const bool is_last_token = (token_idx == expert_end_idx - 1);
                ptx::red_add_rel(
                    workspace.get_l1_full_count_ptr(pool_block_idx % kNumRingBlocks), 
                    is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u
                );
            }
            __syncwarp();
        }

        // W6 peer3 fold done hint: poll while idle, until done or this SM's epilogue arrives at the barrier below
        if (w6p3_hint_d and warp_idx == 0) {
            if (lane_idx == 0) {
                const char* seg = reinterpret_cast<const char*>(w6p3_ctl->seg);
                const uint32_t tag = w6p3::call_tag(seg, w6p3_ctl);
                const uint64_t me = ptx::get_grid_idx();
                const long long max_spins = static_cast<long long>(w6p3_ctl->max_spins);
                long long spins = 0;
                uint64_t done = w6p3::ld_acquire_sys_u64(seg + w6p3_ctl->off_done);
                while (done != tag and spins < max_spins and w6p3::ld_volatile_shared_u64(w6p3_smem) != me) {
                    __nanosleep(128);
                    done = w6p3::ld_acquire_sys_u64(seg + w6p3_ctl->off_done);
                    ++ spins;
                }
                // 1 = acknowledged, 2 = spin bound exhausted (the call's cold adds are skipped), 0 = epilogue first
#ifndef DS41_P3_TIMEOUT_DROP  // C0a (dsv41-engine): fatal instead of skipping the cold adds
                if (done != tag and spins >= max_spins) {
#ifdef DS41_P3_TRAP_PRINTF  // C0a: the message costs the hot kernels a printf frame, so it is opt-in
                    printf("peer3 fold hint: no RTX ack for tag %u (sidecar dead?); trapping\n", tag);
#endif
                    __trap();
                }
#endif
                reinterpret_cast<volatile uint32_t*>(w6p3_smem)[2] = done == tag ? 1u : (spins >= max_spins ? 2u : 0u);
            }
            __syncwarp();
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Zero the inactive sum-of-squares buffer (dirtied by the previous call) while combine reads the active one.
        if constexpr (kWithPostExpertNorm) {
            float* const prev_sum_sq = buffer.get_post_norm_sum_sq_ptr(pn_buf ^ 1u);
            for (uint32_t i = sm_idx * kNumDispatchThreads + thread_idx; i < pn_prev_dirty; i += kNumSMs * kNumDispatchThreads)
                prev_sum_sq[i] = 0.0f;
        }

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                workspace.get_l1_task_count_ptr()[0] = 0;
                workspace.get_l1_task_count_ptr()[1] = 0;
                workspace.get_l2_task_count_ptr()[0] = 0;
                workspace.get_l2_task_count_ptr()[1] = 0;
                *workspace.get_shared_l1_task_count_ptr() = 0;
                *workspace.get_shared_l2_task_count_ptr() = 0;
                if constexpr (kWithPostExpertNorm) {
                    constexpr uint32_t kPostNormSlots = kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u);
                    *workspace.get_post_norm_dirty_count_ptr(pn_buf) = num_tokens * kPostNormSlots;
                    *workspace.get_post_norm_dirty_count_ptr(pn_buf ^ 1u) = 0u;
                    *workspace.get_post_norm_buf_idx_ptr() = pn_buf ^ 1u;
                }
                if (drp_host and not drp_indir) {   // Derpseek static host lane claim counters
                    cumulative_local_expert_recv_stats[12] = 0;
                    cumulative_local_expert_recv_stats[13] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
            if (w6p3_armed_sm0 and warp_idx == 0) {
                // Every SM read has[] before the epilogue grid sync; reset it for the next call
                if (lane_idx < 16)
                    reinterpret_cast<uint32_t*>(w6p3_ctl->has)[lane_idx] = 0xFFFFFFFFu;
                // The call's one statistics wait (as the finish's CTA 0), then the call counter advances
                if (lane_idx == 0) {
                    const char* seg = reinterpret_cast<const char*>(w6p3_ctl->seg);
                    w6p3::wait_done(seg, w6p3_ctl, w6p3::call_tag(seg, w6p3_ctl),
                                    reinterpret_cast<w6p3::GbStats*>(w6p3_ctl->stats));
                    uint32_t* state = reinterpret_cast<uint32_t*>(w6p3_ctl->state);
                    state[0] = w6p3::next_counter(state[0]);
                }
                __syncwarp();
            }
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Read expert token count before clearing
                const auto num_recv_tokens = fast_dispatch ? scheduler.get_num_tokens(i) : static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and drp_recv_stats != nullptr)
                        ptx::red_add(drp_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean per-rank token count
                for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_ptr(j, i) = 0;
                __syncwarp();

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
        }

        // Wait for all ranks to finish cleaning (single-rank fast path: kernel completion orders the next launch)
        if (not fast_dispatch)
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false
        );
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // dsv41 S82: this CTA's box-size clones of the two token maps (prefill-sized kernels only)
        constexpr bool kTrimTokens = LOAD_BLOCK_M >= 32;
        constexpr uint32_t kNumTrimVariants = LOAD_BLOCK_M / 8;
        cute::TmaDescriptor* trim_desc = dsv41_trim::desc + blockIdx.x * 2 * dsv41_trim::kMaxVariants;
        if constexpr (kTrimTokens) {
            DG_STATIC_ASSERT(kNumTrimVariants <= dsv41_trim::kMaxVariants and LOAD_BLOCK_M % 8 == 0, "Invalid trim table");
            DG_STATIC_ASSERT(kNumSMs <= dsv41_trim::kMaxSMs, "Invalid trim table");
            DG_STATIC_ASSERT(sizeof(cute::TmaDescriptor) == 128, "Invalid tensor map size");
            const uint32_t lane = ptx::get_lane_idx();
            #pragma unroll 1
            for (uint32_t v = 0; v < 2 * kNumTrimVariants; ++ v) {
                const auto src = reinterpret_cast<const uint32_t*>(v < kNumTrimVariants ? &tensor_map_l1_acts : &tensor_map_l2_acts);
                reinterpret_cast<uint32_t*>(trim_desc + v)[lane] = src[lane];
            }
            __syncwarp();
            if (lane < 2 * kNumTrimVariants) {
                const uint32_t box_rows = (lane % kNumTrimVariants + 1) * 8;
                asm volatile("tensormap.replace.tile.box_dim.global.b1024.b32 [%0], 1, %1;"
                             :: "l"(reinterpret_cast<uint64_t>(trim_desc + lane)), "r"(box_rows) : "memory");
            }
            __syncwarp();
            ptx::tensor_map_release_gpu();
            if (lane < 2 * kNumTrimVariants)
                ptx::tensor_map_acquire_gpu(trim_desc + lane);
            __syncwarp();
        }

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            if (allt_head and not task_info.is_shared())
                task_info.valid_m = num_tokens;
            const auto tensor_map_a_ptr = task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? (allt_head ? &tensor_map_shared_l1_acts : &tensor_map_l1_acts) :
                                          task_info.block_phase == sched::tiered::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                          task_info.block_phase == sched::tiered::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                        /*task_info.block_phase == sched::tiered::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? (allt_head ? &tensor_map_shared_l1_acts_sf : &tensor_map_l1_acts_sf) :
                                            task_info.block_phase == sched::tiered::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == sched::tiered::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == sched::tiered::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // dsv41 S82: a partial routed task loads only the rows the MMA reads
            const void* a_load_desc = tensor_map_a_ptr;
            uint32_t a_load_bytes = sizeof(SharedStorage::smem_a[0]) * 2;
            if constexpr (kTrimTokens) {
                const uint32_t half_rows = task_info.get_umma_aligned_valid_m() / 2;
                const bool is_l1 = task_info.block_phase == sched::tiered::BlockPhase::Linear1;
                if ((is_l1 or task_info.block_phase == sched::tiered::BlockPhase::Linear2) and half_rows < LOAD_BLOCK_M) {
                    a_load_desc = trim_desc + (is_l1 ? 0u : kNumTrimVariants) + half_rows / 8 - 1;
                    a_load_bytes = half_rows * BLOCK_K * sizeof(a_dtype_t) * 2;
                }
            }

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == sched::tiered::BlockPhase::Linear1 and not allt_head) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                DRP_SPIN(ptx::ld_acq(ptr) != num_expected_tokens,
                         "DERPSEEK MegaMoE stuck: L1 token arrival, block %u pool block %u expert %u expected %u have %u allt %d\n",
                         blockIdx.x, pool_block_idx, task_info.local_expert_idx, num_expected_tokens, ptx::ld_acq(ptr), (int) allt_head);
            } else if (task_info.block_phase == sched::tiered::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * (kIsGated ? 2u : 1u);
                DRP_SPIN(ptx::ld_acq(ptr) != num_expected_blocks,
                         "DERPSEEK MegaMoE stuck: shared L2 waits for shared L1, block %u expected %u have %u\n",
                         blockIdx.x, num_expected_blocks, ptx::ld_acq(ptr));
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == sched::tiered::BlockPhase::Linear2)
                    l2_k_block_dependency.wait(k_block_idx);

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = allt_head and task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? 0u : block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t sfa_m_idx = allt_head and task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? 0u : block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / 128);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        a_load_desc, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(a_load_bytes + sizeof(SharedStorage::smem_sfa[0]) * 2);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        // Derpseek: this CTA's host-based clones of the four routed weight / SF maps (see derpseek_host)
        // The clones are written before this call's dependency wait, so under PDL a call may write them while the previous
        // MegaMoE call (another layer, same JIT module) still loads through its own: each layer has its own table (its
        // device address in control words 14-15); the module-global table is only the fallback.
        cute::TmaDescriptor* drp_desc = derpseek_host::desc + blockIdx.x * 4;
        uint64_t drp_tbl = 0ull;
        if (drp_host) {
            drp_tbl = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats)[7];
            if (drp_tbl != 0)
                drp_desc = reinterpret_cast<cute::TmaDescriptor*>(drp_tbl) + blockIdx.x * 4;
        }
        if (drp_host) {
            DG_STATIC_ASSERT(kNumSMs <= derpseek_host::kMaxSMs, "Invalid Derpseek host-map table");
            DG_STATIC_ASSERT(sizeof(cute::TmaDescriptor) == 128, "Invalid tensor map size");
            const uint32_t lane = ptx::get_lane_idx();
            if constexpr (kUseCsfScales) {
                // Only clone L1 and L2 weight descriptors (slots 0 and 2); routed scales come from inline 1-bit CSF.
                // Cache initialized per-layer descriptors in unused slot 1 metadata so steady-state launches skip
                // descriptor copies, tensormap.replace, and GPU-wide tensormap release/acquire fences.
                const uint64_t base0 = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats + 2)[0];
                const uint64_t base2 = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats + 2)[2];
                const uint64_t l1_sig = reinterpret_cast<const uint64_t*>(&tensor_map_l1_weights)[1];
                const uint64_t l2_sig = reinterpret_cast<const uint64_t*>(&tensor_map_l2_weights)[1];
                uint64_t* const cache_meta = reinterpret_cast<uint64_t*>(drp_desc + 1);
                constexpr uint64_t kDrpCsfCacheTag = 0x44525043534631ULL;
                const bool drp_cached =
                    (drp_tbl != 0ull) &&
                    (cache_meta[0] == kDrpCsfCacheTag) &&
                    (cache_meta[1] == base0) &&
                    (cache_meta[2] == base2) &&
                    (cache_meta[3] == l1_sig) &&
                    (cache_meta[4] == l2_sig);
                if (not drp_cached) {
                    reinterpret_cast<uint32_t*>(drp_desc + 0)[lane] = reinterpret_cast<const uint32_t*>(&tensor_map_l1_weights)[lane];
                    reinterpret_cast<uint32_t*>(drp_desc + 2)[lane] = reinterpret_cast<const uint32_t*>(&tensor_map_l2_weights)[lane];
                    __syncwarp();
                    if (lane == 0u or lane == 2u) {
                        const uint64_t base = (lane == 0u) ? base0 : base2;
                        asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;"
                                     :: "l"(reinterpret_cast<uint64_t>(drp_desc + lane)), "l"(base) : "memory");
                    }
                    __syncwarp();
                    ptx::tensor_map_release_gpu();
                    if (lane == 0u or lane == 2u)
                        ptx::tensor_map_acquire_gpu(drp_desc + lane);
                    if (drp_tbl != 0ull and lane == 0u) {
                        cache_meta[1] = base0;
                        cache_meta[2] = base2;
                        cache_meta[3] = l1_sig;
                        cache_meta[4] = l2_sig;
                        cache_meta[0] = kDrpCsfCacheTag;
                    }
                    __syncwarp();
                }
            } else if constexpr (kL1OnlySparse) {
                // Only clone L1 weight and L1 SF descriptors (slots 0 and 1); cache signatures in unused slot 2.
                const uint64_t base0 = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats + 2)[0];
                const uint64_t base1 = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats + 2)[1];
                const uint64_t l1_sig = reinterpret_cast<const uint64_t*>(&tensor_map_l1_weights)[1];
                const uint64_t sf_sig = reinterpret_cast<const uint64_t*>(&tensor_map_l1_weights_sf)[1];
                uint64_t* const cache_meta = reinterpret_cast<uint64_t*>(drp_desc + 2);
                constexpr uint64_t kDrpL1CacheTag = 0x4452504C315346ULL;
                const bool drp_cached =
                    (drp_tbl != 0ull) &&
                    (cache_meta[0] == kDrpL1CacheTag) &&
                    (cache_meta[1] == base0) &&
                    (cache_meta[2] == base1) &&
                    (cache_meta[3] == l1_sig) &&
                    (cache_meta[4] == sf_sig);
                if (not drp_cached) {
                    reinterpret_cast<uint32_t*>(drp_desc + 0)[lane] = reinterpret_cast<const uint32_t*>(&tensor_map_l1_weights)[lane];
                    reinterpret_cast<uint32_t*>(drp_desc + 1)[lane] = reinterpret_cast<const uint32_t*>(&tensor_map_l1_weights_sf)[lane];
                    __syncwarp();
                    if (lane < 2u) {
                        const uint64_t base = (lane == 0u) ? base0 : base1;
                        asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;"
                                     :: "l"(reinterpret_cast<uint64_t>(drp_desc + lane)), "l"(base) : "memory");
                    }
                    __syncwarp();
                    ptx::tensor_map_release_gpu();
                    if (lane < 2u)
                        ptx::tensor_map_acquire_gpu(drp_desc + lane);
                    if (drp_tbl != 0ull and lane == 0u) {
                        cache_meta[1] = base0;
                        cache_meta[2] = base1;
                        cache_meta[3] = l1_sig;
                        cache_meta[4] = sf_sig;
                        cache_meta[0] = kDrpL1CacheTag;
                    }
                    __syncwarp();
                }
            } else {
                #pragma unroll 1
                for (uint32_t v = 0; v < 4; ++ v) {
                    const auto src = reinterpret_cast<const uint32_t*>(v == 0 ? &tensor_map_l1_weights : v == 1 ? &tensor_map_l1_weights_sf :
                                                                       v == 2 ? &tensor_map_l2_weights : &tensor_map_l2_weights_sf);
                    reinterpret_cast<uint32_t*>(drp_desc + v)[lane] = src[lane];
                }
                __syncwarp();
                if (lane < 4) {
                    const uint64_t base = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats + 2)[lane];
                    asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;"
                                 :: "l"(reinterpret_cast<uint64_t>(drp_desc + lane)), "l"(base) : "memory");
                }
                __syncwarp();
                ptx::tensor_map_release_gpu();
                if (lane < 4)
                    ptx::tensor_map_acquire_gpu(drp_desc + lane);
                __syncwarp();
            }
        }
        const uint8_t*  csf_l1_packets  = nullptr;
        const uint32_t* csf_l1_overflow = nullptr;
        const uint8_t*  csf_l2_packets  = nullptr;
        const uint32_t* csf_l2_overflow = nullptr;
        if constexpr (kUseCsfScales) {
            const auto* const csf_desc = reinterpret_cast<const derpseek_host::CsfLayerDescriptor*>(
                reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats)[2]);
            csf_l1_packets  = csf_desc->l1_packets;
            csf_l1_overflow = csf_desc->l1_overflow;
            csf_l2_packets  = csf_desc->l2_packets;
            csf_l2_overflow = csf_desc->l2_overflow;
        }
        task_info_t task_info;
        bool drp_slot_map_ready = false;
        while (scheduler.get_next_task(task_info)) {
            if (allt_head and not task_info.is_shared())
                task_info.valid_m = num_tokens;
            bool drp_row = false;
            uint32_t drp_expert_idx = task_info.local_expert_idx;
            if (drp_host and not task_info.is_shared()) {
                if (drp_indir) {
                    if (not drp_slot_map_ready) {
                        shared_storage.drp_slot_map_barrier.wait(0);
                        drp_slot_map_ready = true;
                    }
                    const int32_t mapped_slot = shared_storage.drp_slot_map[task_info.local_expert_idx];
                    drp_row = mapped_slot < 0;
                    drp_expert_idx = drp_row
                        ? (mapped_slot <= -2 ? static_cast<uint32_t>(-mapped_slot - 2) : task_info.local_expert_idx)
                        : static_cast<uint32_t>(mapped_slot);
                } else {
                    drp_row = task_info.local_expert_idx < drp_num_host;
                    drp_expert_idx = drp_row ? task_info.local_expert_idx : (task_info.local_expert_idx - drp_num_host);
                }
            }
            const cute::TmaDescriptor* tensor_map_b_ptr = drp_row ? (task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? drp_desc : drp_desc + 2) :
                                          task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          task_info.block_phase == sched::tiered::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          task_info.block_phase == sched::tiered::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*task_info.block_phase == sched::tiered::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const cute::TmaDescriptor* tensor_map_sfb_ptr = drp_row ? (task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? drp_desc + 1 : drp_desc + 3) :
                                            task_info.block_phase == sched::tiered::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            task_info.block_phase == sched::tiered::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            task_info.block_phase == sched::tiered::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*task_info.block_phase == sched::tiered::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = math::ceil_div(shape_k, BLOCK_K);

            if constexpr (kUseCsfScales) {
                if (not task_info.is_shared()) {
                    DG_STATIC_ASSERT(BLOCK_N == 128 and BLOCK_K == 128, "Inline 1-bit CSF requires BLOCK_N=128 and BLOCK_K=128");
                    DG_STATIC_ASSERT(L1_SHAPE_K / BLOCK_K <= 64 and L2_SHAPE_K / BLOCK_K <= 64, "Inline 1-bit CSF requires <= 64 K-blocks");
                    const uint32_t lane = ptx::get_lane_idx();
                    const bool is_l1 = (task_info.block_phase == sched::tiered::BlockPhase::Linear1);
                    const uint8_t*  const pkts_all = is_l1 ? csf_l1_packets  : csf_l2_packets;
                    const uint32_t* const ovf_all  = is_l1 ? csf_l1_overflow : csf_l2_overflow;
                    const uint32_t csf_n_tiles = shape_n / 128u;
                    const uint32_t csf_ntile = task_info.local_expert_idx * csf_n_tiles + n_block_idx;
                    const uint32_t hdr_off = 128u + num_k_blocks * 64u;
                    const uint32_t pkt_bytes = hdr_off + 16u + kCsfInlineExc * 4u;
                    const uint32_t n_idx_row = drp_expert_idx * shape_n + n_block_idx * BLOCK_N;
                    const uint32_t tile_base = (drp_expert_idx * csf_n_tiles + n_block_idx) * num_k_blocks;
                    constexpr uint32_t kNumWeightBytes = sizeof(SharedStorage::smem_b[0]) * 2 /
                        (kIsWeightFP8 ? 1 : 2);
                    // Overlap K-block 0 TMA weight load with the 4.5 KiB CSF packet load into SMEM.
                    // full_barriers[stage_idx].arrive_and_expect_tx is issued after smem_sfb[stage_idx]
                    // is decoded and fenced; TMA may complete into smem_b[stage_idx] concurrently.
                    if (num_k_blocks > 0u) {
                        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                        if (cute::elect_one_sync()) {
                            const uint32_t wk0 = 0u;
                            const uint32_t wn0 = kTiledWeights ? (tile_base * BLOCK_N) : n_idx_row;
                            if (fast_dispatch) {
                                constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, false, kEvictFirst>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], wk0, wn0, 2);
                            } else {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], wk0, wn0, 2);
                            }
                        }
                    }
                    // Parallel warp-coalesced uint4 copy of entire N-tile CSF packet into SMEM (bypasses TMA FIFO queue!).
                    const uint4* const src_u4 = reinterpret_cast<const uint4*>(
                        pkts_all + static_cast<uint64_t>(csf_ntile) * pkt_bytes);
                    uint4* const dst_u4 = reinterpret_cast<uint4*>(shared_storage.smem_csf_pkt);
                    const uint32_t num_u4 = pkt_bytes >> 4;
                    const uint4 v0 = (lane       < num_u4) ? src_u4[lane      ] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v1 = (lane +  32 < num_u4) ? src_u4[lane +  32] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v2 = (lane +  64 < num_u4) ? src_u4[lane +  64] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v3 = (lane +  96 < num_u4) ? src_u4[lane +  96] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v4 = (lane + 128 < num_u4) ? src_u4[lane + 128] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v5 = (lane + 160 < num_u4) ? src_u4[lane + 160] : make_uint4(0u, 0u, 0u, 0u);
                    if (lane       < num_u4) dst_u4[lane      ] = v0;
                    if (lane +  32 < num_u4) dst_u4[lane +  32] = v1;
                    if (lane +  64 < num_u4) dst_u4[lane +  64] = v2;
                    if (lane +  96 < num_u4) dst_u4[lane +  96] = v3;
                    if (lane + 128 < num_u4) dst_u4[lane + 128] = v4;
                    if (lane + 160 < num_u4) dst_u4[lane + 160] = v5;
                    #pragma unroll 1
                    for (uint32_t i = lane + 192u; i < num_u4; i += 32u) {
                        dst_u4[i] = src_u4[i];
                    }
                    __syncwarp();
                    const uint32_t csf_base4 = reinterpret_cast<const uint32_t*>(shared_storage.smem_csf_pkt)[lane];
                    const uint32_t csf_base_b0 = ((csf_base4      ) & 0xFFu) * 0x01010101u;
                    const uint32_t csf_base_b1 = ((csf_base4 >>  8) & 0xFFu) * 0x01010101u;
                    const uint32_t csf_base_b2 = ((csf_base4 >> 16) & 0xFFu) * 0x01010101u;
                    const uint32_t csf_base_b3 = ((csf_base4 >> 24) & 0xFFu) * 0x01010101u;
                    const uint32_t* const hdr32 = reinterpret_cast<const uint32_t*>(shared_storage.smem_csf_pkt + hdr_off);
                    const uint64_t csf_exc_mask = static_cast<uint64_t>(hdr32[0]) | (static_cast<uint64_t>(hdr32[1]) << 32);
                    const uint32_t csf_exc_count = hdr32[2];
                    const uint32_t ovf_off = hdr32[3];
                    const uint16_t* const smem_csf_bits = reinterpret_cast<const uint16_t*>(shared_storage.smem_csf_pkt + 128u);
                    const uint32_t* const smem_csf_inline = hdr32 + 4u;
                    const uint32_t* const gmem_csf_ovf = ovf_all + ovf_off;
                    uint32_t csf_exc_pos = 0u;

                    if (csf_exc_count <= kCsfInlineExc) {
                        // Fast path (99.2% of L1 tiles, 100.0% of L2 tiles): pure SMEM, batch 2 K-blocks per fence!
                        // Safe for any kNumStages >= 2: empty_barriers[stage1] depends on (k+1 - kNumStages) < k.
                        auto decode_one = [&](uint32_t kb, uint32_t stg) {
                            const uint32_t bits16 = static_cast<uint32_t>(smem_csf_bits[kb * 32u + lane]);
                            const uint32_t p0 = csf_base_b0 + ((((bits16      ) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p1 = csf_base_b1 + ((((bits16 >>  4) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p2 = csf_base_b2 + ((((bits16 >>  8) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p3 = csf_base_b3 + ((((bits16 >> 12) & 0xFu) * 0x00204081u) & 0x01010101u);
                            uint32_t* const sfb_u32 = shared_storage.smem_sfb[stg];
                            *reinterpret_cast<uint4*>(sfb_u32 + lane * 4u) = make_uint4(p0, p1, p2, p3);
                            if ((csf_exc_mask >> kb) & 1ull) {
                                __syncwarp();
                                uint8_t* const sfb_u8 = reinterpret_cast<uint8_t*>(sfb_u32);
                                const uint32_t idx = csf_exc_pos + lane;
                                const uint32_t rec = (idx < csf_exc_count) ? smem_csf_inline[idx] : 0xFF000000u;
                                const bool hit = ((rec >> 24) == kb);
                                const uint32_t mask = __ballot_sync(0xffffffffu, hit);
                                if (hit)
                                    sfb_u8[rec & 0x1FFu] = static_cast<uint8_t>((rec >> 16) & 0xFFu);
                                csf_exc_pos += __popc(mask);
                                if (mask == 0xffffffffu) {
                                    const uint32_t idx2 = csf_exc_pos + lane;
                                    const uint32_t rec2 = (idx2 < csf_exc_count) ? smem_csf_inline[idx2] : 0xFF000000u;
                                    const bool hit2 = ((rec2 >> 24) == kb);
                                    const uint32_t mask2 = __ballot_sync(0xffffffffu, hit2);
                                    if (hit2)
                                        sfb_u8[rec2 & 0x1FFu] = static_cast<uint8_t>((rec2 >> 16) & 0xFFu);
                                    csf_exc_pos += __popc(mask2);
                                }
                            }
                        };
                        auto issue_b = [&](uint32_t kb, uint32_t stg, bool ef) {
                            const uint32_t wk = kTiledWeights ? 0u : (kb * BLOCK_K);
                            const uint32_t wn = kTiledWeights ? ((tile_base + kb) * BLOCK_N) : n_idx_row;
                            if (ef) {
                                constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, false, kEvictFirst>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stg], shared_storage.smem_b[stg], wk, wn, 2);
                            } else {
                                tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(
                                    tensor_map_b_ptr, &shared_storage.full_barriers[stg], shared_storage.smem_b[stg], wk, wn, 2);
                            }
                            if (is_leader_cta) {
                                shared_storage.full_barriers[stg].arrive_and_expect_tx(kNumWeightBytes);
                            } else {
                                shared_storage.full_barriers[stg].arrive(0u);
                            }
                        };
                        uint32_t k_block_idx = 0u;
                        #pragma unroll 2
                        for (; k_block_idx + 1u < num_k_blocks; ) {
                            const uint32_t kb0 = k_block_idx;
                            const uint32_t stg0 = stage_idx;
                            if (kb0 != 0u)
                                shared_storage.empty_barriers[stg0].wait(phase ^ 1);
                            decode_one(kb0, stg0);
                            advance_pipeline(k_block_idx);

                            const uint32_t kb1 = k_block_idx;
                            const uint32_t stg1 = stage_idx;
                            shared_storage.empty_barriers[stg1].wait(phase ^ 1);
                            decode_one(kb1, stg1);
                            advance_pipeline(k_block_idx);

                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                if (kb0 == 0u) {
                                    if (is_leader_cta) {
                                        shared_storage.full_barriers[stg0].arrive_and_expect_tx(kNumWeightBytes);
                                    } else {
                                        shared_storage.full_barriers[stg0].arrive(0u);
                                    }
                                } else {
                                    issue_b(kb0, stg0, fast_dispatch);
                                }
                                issue_b(kb1, stg1, fast_dispatch);
                            }
                            __syncwarp();
                        }
                        if (k_block_idx < num_k_blocks) {
                            if (k_block_idx != 0u)
                                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                            decode_one(k_block_idx, stage_idx);
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                if (k_block_idx == 0u) {
                                    if (is_leader_cta) {
                                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes);
                                    } else {
                                        shared_storage.full_barriers[stage_idx].arrive(0u);
                                    }
                                } else {
                                    issue_b(k_block_idx, stage_idx, fast_dispatch);
                                }
                            }
                            __syncwarp();
                            advance_pipeline(k_block_idx);
                        }
                    } else {
                        // Rare <0.8% overflow tiles (>64 exceptions): load up to 256 overflow records into SMEM.
                        const uint32_t ovf_in_smem = cute::min(csf_exc_count - kCsfInlineExc, kCsfMaxSmemOvf);
                        const uint32_t ovf_u4 = (ovf_in_smem + 3u) >> 2;
                        const uint4* const ovf_src = reinterpret_cast<const uint4*>(gmem_csf_ovf);
                        uint4* const ovf_dst = reinterpret_cast<uint4*>(shared_storage.smem_csf_ovf);
                        const uint4 o0 = (lane      < ovf_u4) ? ovf_src[lane     ] : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 o1 = (lane + 32 < ovf_u4) ? ovf_src[lane + 32] : make_uint4(0u, 0u, 0u, 0u);
                        if (lane      < ovf_u4) ovf_dst[lane     ] = o0;
                        if (lane + 32 < ovf_u4) ovf_dst[lane + 32] = o1;
                        __syncwarp();
                        #pragma unroll 1
                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            if (k_block_idx != 0u)
                                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                            const uint32_t k_idx = k_block_idx * BLOCK_K;
                            const uint32_t bits16 = static_cast<uint32_t>(smem_csf_bits[k_block_idx * 32u + lane]);
                            const uint32_t p0 = csf_base_b0 + ((((bits16      ) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p1 = csf_base_b1 + ((((bits16 >>  4) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p2 = csf_base_b2 + ((((bits16 >>  8) & 0xFu) * 0x00204081u) & 0x01010101u);
                            const uint32_t p3 = csf_base_b3 + ((((bits16 >> 12) & 0xFu) * 0x00204081u) & 0x01010101u);
                            uint32_t* const sfb_u32 = shared_storage.smem_sfb[stage_idx];
                            *reinterpret_cast<uint4*>(sfb_u32 + lane * 4u) = make_uint4(p0, p1, p2, p3);
                            if ((csf_exc_mask >> k_block_idx) & 1ull) {
                                __syncwarp();
                                csf_exc_pos = derpseek_host::csf_patch_exceptions_slow(
                                    reinterpret_cast<uint8_t*>(sfb_u32), smem_csf_inline, shared_storage.smem_csf_ovf, gmem_csf_ovf,
                                    csf_exc_pos, csf_exc_count, k_block_idx, lane);
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                if (k_block_idx != 0u) {
                                    const uint32_t wk = kTiledWeights ? 0u : k_idx;
                                    const uint32_t wn = kTiledWeights ? ((tile_base + k_block_idx) * BLOCK_N) : n_idx_row;
                                    if (fast_dispatch) {
                                        constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
                                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, false, kEvictFirst>(
                                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], wk, wn, 2);
                                    } else {
                                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(
                                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], wk, wn, 2);
                                    }
                                }
                                if (is_leader_cta) {
                                    shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes);
                                } else {
                                    shared_storage.full_barriers[stage_idx].arrive(0u);
                                }
                            }
                            __syncwarp();
                        }
                    }
                    continue;
                }
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t n_idx = task_info.is_shared()
                    ? n_block_idx * BLOCK_N
                    : (kTiledWeights
                        ? (((drp_expert_idx * (shape_n / BLOCK_N) + n_block_idx) * num_k_blocks + k_block_idx) * BLOCK_N)
                        : (drp_expert_idx * shape_n + n_block_idx * BLOCK_N));
                uint32_t k_idx = (not task_info.is_shared() and kTiledWeights) ? 0u : (k_block_idx * BLOCK_K);
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared() ? k_block_idx * (BLOCK_K / 128) : drp_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / 128);

                // TMA copy weights with SF
                if (cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), k_idx, n_idx, 2);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else if (fast_dispatch) {
                        // dsv41 H6: decode-sized call (T <= 64): each routed weight / SF tile is read once per launch,
                        // so its L2 lines are evict-first and do not displace the reused data (tokens, SFA, L1 outputs,
                        // combine rows), as DeepGEMM 2.8's nvfp4 MegaMoE does for decode-shaped calls
                        constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, false, kEvictFirst>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, n_idx, 2);
                        tma::copy<BLOCK_N, 1, 0, uint32_t, false, kEvictFirst>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                    }
                    if (not task_info.is_shared() and not fast_dispatch) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, n_idx, 2);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                    }
                    if (not task_info.is_shared()) {
                        if (is_leader_cta) {
                            constexpr uint32_t kNumWeightBytes = sizeof(SharedStorage::smem_b[0]) * 2 /
                                (kIsWeightFP8 ? 1 : 2);
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    weight_dtype_t, a_dtype_t, float, cutlass::float_ue8m0_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                shared_b_dtype_t, a_dtype_t, float, cutlass::float_ue8m0_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t), "Weight SMEM descriptors must use identical addressing");
            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K, kSwizzleAMode>(shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K, kSwizzleBMode>(shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_info_t task_info;
            while (scheduler.get_next_task(task_info)) {
            if (allt_head and not task_info.is_shared())
                task_info.valid_m = num_tokens;
                const auto num_k_blocks = task_info.shape_k / BLOCK_K;

                // Dynamic update of UMMA N based on effective M
                auto& instr_desc = task_info.is_shared() ? shared_instr_desc : routed_instr_desc;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t umma_k_block_idx = 0; umma_k_block_idx < BLOCK_K / UMMA_BLOCK_K; ++ umma_k_block_idx) {
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + umma_k_block_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] + umma_k_block_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

                            // Issue UMMA
                            #pragma unroll
                            for (uint32_t k = 0; k < UMMA_BLOCK_K / UMMA_K; ++ k) {
                                const auto runtime_instr_desc =
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k, k);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_M * sizeof(a_dtype_t), k * UMMA_K);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(b_desc_base_lo, umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_N * sizeof(weight_dtype_t), k * UMMA_K);
                                ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                    b_desc, a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or umma_k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    kTmemStartColOfSFB, kTmemStartColOfSFA);
                            }
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Do mainloop by the leader CTA
        if (is_leader_cta) {
            if constexpr (kL1OnlySparse)
                scheduler.use_sparse_num_blocks(sparse_num_blocks);
            if (fast_dispatch)
                scheduler.use_local_counts(fd_counts, get_fd_ready());
            if (r1_flag)  // dsv41 R1: the scheduler's early-shared-weights wait spins on the router's flag too
                scheduler.use_r1(&w6c11->ready, &w6c11->r1_fallbacks);
            // Derpseek host lane: control word 10 = lane clusters (the last ones; 0 = off).
            // Static DRPS uses control words 12-13 as host claim counters; dynamic DRPI stores layer_epoch
            // in words 12-13, so it uses the unused [1] slots of workspace l1/l2 task counters instead.
            if (drp_host) {
                const uint32_t drp_lane = get_drp_lane();
                if (drp_lane != 0) {
                    uint32_t* const drp_cnt1 = drp_indir ? workspace.get_l1_task_count_ptr() + 1
                                                         : reinterpret_cast<uint32_t*>(cumulative_local_expert_recv_stats + 12);
                    uint32_t* const drp_cnt2 = drp_indir ? workspace.get_l2_task_count_ptr() + 1
                                                         : reinterpret_cast<uint32_t*>(cumulative_local_expert_recv_stats + 13);
                    scheduler.use_host_lane(drp_num_host, drp_cnt1, drp_cnt2,
                                            blockIdx.x / 2 >= kNumSMs / 2 - drp_lane, drp_lane,
                                            drp_indir ? cumulative_local_expert_recv_stats + 16 : nullptr,
                                            drp_indir ? shared_storage.drp_slot_map : nullptr,
                                            drp_indir ? &shared_storage.drp_slot_map_barrier : nullptr);
                }
            }
            scheduler.mainloop(num_tokens);
        }
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            if (allt_head and not task_info.is_shared())
                task_info.valid_m = num_tokens;
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Now we can release the task
            scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if (task_info.block_phase == sched::tiered::BlockPhase::Linear1 or task_info.block_phase == sched::tiered::BlockPhase::SharedLinear1) {
                if constexpr (kL1OnlySparse and not kIsGated) {
                    constexpr bool kSparseCompactCapable = (BLOCK_M == 16) and (WG_BLOCK_M == 8) and (STORE_BLOCK_M == 8);
                    constexpr uint32_t kMetaStride = 258u;
                    auto relu2_pack_bf16 = [](uint32_t a_bits, uint32_t b_bits) -> uint32_t {
                        float2 f = {__uint_as_float(a_bits), __uint_as_float(b_bits)};
                        float2 v = __bfloat1622float2(__float22bfloat162_rn(f));
                        v.x = fmaxf(v.x, 0.0f);
                        v.y = fmaxf(v.y, 0.0f);
                        nv_bfloat162 out = __float22bfloat162_rn(__fmul2_rn(v, v));
                        return *reinterpret_cast<uint32_t*>(&out);
                    };

                    bool did_compact = false;
                    if constexpr (kSparseCompactCapable) {
                      if (sparse_act_idx != nullptr and sparse_act_cnt != nullptr) {
                        did_compact = true;
                        // Decode/verify (T <= 32, BLOCK_M == 16, WG_BLOCK_M == 8, STORE_BLOCK_M == 8).
                        if (epilogue_wg_idx * WG_BLOCK_M < valid_m) {
                            uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M;
                            uint32_t values[ATOM_M];
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                   values[0], values[1], values[2], values[3]);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                   values[4], values[5], values[6], values[7]);
                            cutlass::arch::fence_view_async_tmem_load();
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);

                            uint32_t row = lane_idx % 8;
                            uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                                (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                                row * (kNumBankGroupBytes * 8) +
                                (col ^ row) * kNumBankGroupBytes;
                            ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                                relu2_pack_bf16(values[0], values[1]),
                                relu2_pack_bf16(values[2], values[3]),
                                relu2_pack_bf16(values[4], values[5]),
                                relu2_pack_bf16(values[6], values[7]),
                                smem_ptr
                            );
                        } else {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                        if (epilogue_wg_idx == 0) {
                            // Record block metadata once from n_block_idx == 0.
                            if (n_block_idx == 0 and epilogue_thread_idx == 0) {
                                int32_t* meta = sparse_block_meta + static_cast<size_t>(pool_block_idx) * kMetaStride;
                                meta[0] = static_cast<int32_t>(task_info.local_expert_idx);
                                meta[1] = static_cast<int32_t>(valid_m);
                                for (uint32_t r = 0; r < valid_m; ++ r) {
                                    const auto src_m = *workspace.get_token_src_metadata_ptr(pool_m_idx + r);
                                    meta[2 + r] = static_cast<int32_t>((src_m.token_idx << 8) | src_m.topk_idx);
                                }
                            }

                            // 128 threads = 1 thread per neuron c in [0..127] within n_block_idx.
                            const uint32_t c = epilogue_thread_idx;
                            const uint32_t half_n = c >> 6;
                            const uint32_t bg = (c >> 3) & 7u;
                            const uint32_t elem = c & 7u;
                            nv_bfloat16 vals[BLOCK_M];
                            bool active = false;
                            for (uint32_t r = 0; r < valid_m; ++ r) {
                                const uint32_t wg = r >> 3;
                                const uint32_t row_r = r & 7u;
                                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(shared_storage.smem_d.l2[wg]) +
                                    half_n * STORE_BLOCK_M * kSwizzleCDMode +
                                    row_r * kSwizzleCDMode +
                                    (bg ^ row_r) * kNumBankGroupBytes;
                                const nv_bfloat16 v = reinterpret_cast<const nv_bfloat16*>(ptr)[elem];
                                vals[r] = v;
                                active = active or ((__bfloat16_as_ushort(v) & 0x7FFFu) != 0u);
                            }
                            const uint32_t mask = __ballot_sync(0xffffffffu, active);
                            const uint32_t warp_cnt = __popc(mask);
                            // Deterministic tile-canonical compaction: reuse first 16 bytes of smem_d.l2[0]
                            // (all 128 threads already hold vals[] in registers) for a zero-atomic 4-warp scan.
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx);
                            uint32_t* warp_cnts = reinterpret_cast<uint32_t*>(shared_storage.smem_d.l2[0]);
                            if (lane_idx == 0)
                                warp_cnts[warp_idx_in_wg] = warp_cnt;
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx);
                            uint32_t base = 0u;
                            #pragma unroll
                            for (uint32_t w = 0; w < 4; ++ w) {
                                if (w < warp_idx_in_wg)
                                    base += warp_cnts[w];
                            }
                            const uint32_t tile_total = warp_cnts[0] + warp_cnts[1] + warp_cnts[2] + warp_cnts[3];
                            if (active) {
                                const uint32_t pos = n_idx + base + __popc(mask & ((1u << lane_idx) - 1u));
                                const size_t entry = static_cast<size_t>(pool_block_idx) * L1_SHAPE_N + pos;
                                sparse_act_idx[entry] = static_cast<uint16_t>(n_idx + c);
                                nv_bfloat16* dst = sparse_act_val + entry * BLOCK_M;
                                for (uint32_t r = 0; r < valid_m; ++ r)
                                    dst[r] = vals[r];
                            }
                            if (epilogue_thread_idx == 0) {
                                constexpr size_t kNumSparseTiles = L1_SHAPE_N / BLOCK_N;
                                sparse_act_cnt[static_cast<size_t>(pool_block_idx) * kNumSparseTiles + n_block_idx] =
                                    static_cast<int32_t>(tile_total);
                            }
                        }
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            ptx::red_add(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                            if (sparse_tile_done != nullptr and sparse_ready_chunks != nullptr) {
                                int32_t prev = 0;
                                asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                                             : "=r"(prev)
                                             : "l"(sparse_tile_done + pool_block_idx)
                                             : "memory");
                                if (prev == static_cast<int32_t>(L1_SHAPE_N / BLOCK_N) - 1) {
                                    constexpr int32_t kNumSparseTiles = static_cast<int32_t>(L1_SHAPE_N / BLOCK_N);
                                    DG_STATIC_ASSERT(kNumSparseTiles <= 32, "Too many sparse tiles for uint32 mask");
                                    uint32_t non_empty_mask = 0u;
                                    for (int32_t t = 0; t < kNumSparseTiles; ++t) {
                                        int32_t t_cnt = 0;
                                        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                                                     : "=r"(t_cnt)
                                                     : "l"(sparse_act_cnt + static_cast<size_t>(pool_block_idx) * kNumSparseTiles + t)
                                                     : "memory");
                                        if (t_cnt > 0)
                                            non_empty_mask |= (1u << t);
                                    }
                                    const int32_t n_chunks = __popc(non_empty_mask);
                                    if (n_chunks > 0) {
                                        int32_t c_base = 0;
                                        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                                                     : "=r"(c_base)
                                                     : "l"(sparse_ready_chunk_tail), "r"(n_chunks)
                                                     : "memory");
                                        int32_t out_idx = 0;
                                        for (int32_t t = 0; t < kNumSparseTiles; ++t) {
                                            if (non_empty_mask & (1u << t)) {
                                                const int32_t packed_plus1 = ((static_cast<int32_t>(pool_block_idx) << 8) | t) + 1;
                                                asm volatile("st.release.gpu.global.s32 [%0], %1;"
                                                             :: "l"(sparse_ready_chunks + c_base + out_idx), "r"(packed_plus1)
                                                             : "memory");
                                                ++out_idx;
                                            }
                                        }
                                    }
                                    int32_t pub_prev = 0;
                                    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                                                 : "=r"(pub_prev)
                                                 : "l"(sparse_published_blocks)
                                                 : "memory");
                                }
                            }
                        }
                        __syncwarp();
                      }
                    }
                    if (not did_compact) {
                        // Prefill (T > 32): stream dense BF16 ReLU2 directly to sparse_act_val[pool_m_idx + m, n].
                        DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                        constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;
                        if (n_block_idx == 0 and epilogue_thread_idx == 0) {
                            int32_t* meta = sparse_block_meta + static_cast<size_t>(pool_block_idx) * kMetaStride;
                            meta[0] = static_cast<int32_t>(task_info.local_expert_idx);
                            meta[1] = static_cast<int32_t>(valid_m);
                        }
                        #pragma unroll
                        for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                            if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                                ptx::tcgen05_before_thread_sync();
                                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                                break;
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                                uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                                uint32_t values[ATOM_M];
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                       values[0], values[1], values[2], values[3]);
                                cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                       values[4], values[5], values[6], values[7]);
                                cutlass::arch::fence_view_async_tmem_load();
                                if (i == 0 and s > 0)
                                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                                if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                                    ptx::tcgen05_before_thread_sync();
                                    shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                                }
                                uint32_t row = lane_idx % 8;
                                uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                                const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                                    (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                                    i * ATOM_M * kSwizzleCDMode +
                                    row * (kNumBankGroupBytes * 8) +
                                    (col ^ row) * kNumBankGroupBytes;
                                ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                                    relu2_pack_bf16(values[0], values[1]),
                                    relu2_pack_bf16(values[2], values[3]),
                                    relu2_pack_bf16(values[4], values[5]),
                                    relu2_pack_bf16(values[6], values[7]),
                                    smem_ptr
                                );
                            }
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                            const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                            const uint32_t bank_group_idx = lane_idx % 8;
                            #pragma unroll
                            for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                                const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                                const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;
                                if (m_idx_in_block >= valid_m)
                                    break;
                                if (n_block_idx == 0 and (lane_idx % 16) == 0) {
                                    const auto src_m = *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                                    sparse_block_meta[static_cast<size_t>(pool_block_idx) * kMetaStride + 2u + m_idx_in_block] =
                                        static_cast<int32_t>((src_m.token_idx << 8) | src_m.topk_idx);
                                }
                                const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                                    (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                                    row_in_store * kSwizzleCDMode +
                                    (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                                const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));
                                float4* dst = reinterpret_cast<float4*>(
                                    sparse_act_val + static_cast<size_t>(pool_m_idx + m_idx_in_block) * L1_SHAPE_N + n_idx) + (lane_idx % 16);
                                *dst = packed;
                            }
                        }
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                            ptx::red_add(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                        __syncwarp();
                    }
                } else {
                if (not task_info.is_shared()) {
                    // Wait L2 block empty
                    const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                    const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                    DRP_SPIN(ptx::ld_acq(l2_empty_ptr) != num_expected_blocks,
                             "DERPSEEK MegaMoE stuck: L2 ring slot empty wait, block %u pool block %u expected %u have %u\n",
                             blockIdx.x, pool_block_idx, num_expected_blocks, ptx::ld_acq(l2_empty_ptr));
                }

                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                float stored_cached_weight = 1.0f;

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Iterate all atoms in the store block
                    constexpr uint32_t kNumActPairsPerAtom = kIsGated ? 2u : 4u;
                    float2 activation_values[kNumAtomsPerStore][kNumActPairsPerAtom];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        // When per-expert output RMSNorm is active, top-k weights are applied in combine instead.
                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if (not kWithPostExpertNorm and not task_info.is_shared() and (j * ATOM_M) % 32 == 0 and
                            (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                            if (allt_head) {
                                const uint32_t token = epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx;
                                const uint32_t slot = allt_slot(token, task_info.local_expert_idx);
                                stored_cached_weight = slot < kNumTopk ?
                                    buffer.input_topk_weights_buffer.get_base_ptr<float>()[token * kNumTopk + slot] : 0.0f;
                            } else {
                                stored_cached_weight = *buffer.l1_topk_weights_buffer
                                    .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                    .template get_base_ptr<float>();
                            }
                        }

                        // Load weights from register cache
                        float2 weights = {1.0f, 1.0f};
                        if constexpr (not kWithPostExpertNorm) {
                            weights = {
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                            };
                        }

                        // Load from TMEM
                        uint2 raw_values[4];
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               raw_values[0].x, raw_values[0].y, raw_values[1].x, raw_values[1].y);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               raw_values[2].x, raw_values[2].y, raw_values[3].x, raw_values[3].y);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        auto fp32_values = reinterpret_cast<float2*>(raw_values);
                        if constexpr (kIsGated) {
                            // Apply SwiGLU: gate * sigmoid(alpha * gate) * (up + beta)
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
                                auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + 1]);

                                // Clamp
                                if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                    bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                    bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                                }

                                // SwiGLU
                                const auto gate = __bfloat1622float2(bf16_gate);
                                auto sigmoid_input = gate;
                                if constexpr (kActivationAlpha != 1.0f)
                                    sigmoid_input = __fmul2_rn(
                                        sigmoid_input, {kActivationAlpha, kActivationAlpha});
                                auto neg_gate_exp = make_float2(
                                    kFastMath ? __expf(-sigmoid_input.x) : expf(-sigmoid_input.x),
                                    kFastMath ? __expf(-sigmoid_input.y) : expf(-sigmoid_input.y));
                                const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                float2 gated;
                                if constexpr (kFastMath) {
                                    gated = __fmul2_rn(
                                        gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                                } else {
                                    gated = {gate.x / denom.x, gate.y / denom.y};
                                }
                                auto up = __bfloat1622float2(bf16_up);
                                if constexpr (kActivationBeta != 0.0f)
                                    up = __fadd2_rn(up, {kActivationBeta, kActivationBeta});
                                activation_values[i][k] = __fmul2_rn(
                                    __fmul2_rn(gated, up), weights);
                            }
                        } else {
                            // Non-gated ReLU2: bf16(max(bf16(x), 0)^2)
                            #pragma unroll
                            for (uint32_t k = 0; k < 4; ++ k) {
                                auto val = __bfloat1622float2(__float22bfloat162_rn(fp32_values[k]));
                                val.x = fmaxf(val.x, 0.0f);
                                val.y = fmaxf(val.y, 0.0f);
                                val = __fmul2_rn(val, val);
                                val = __bfloat1622float2(__float22bfloat162_rn(val));
                                if constexpr (kWithPostExpertNorm) {
                                    activation_values[i][k] = val;
                                } else {
                                    activation_values[i][k] = __fmul2_rn(val, weights);
                                }
                            }
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumActPairsPerAtom; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level, gated only: non-gated warps own full 32-col SF groups)
                        if constexpr (kIsGated) {
                            if (lane_idx < 4)
                                shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to FP8 E4M3 and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Reduce amax (warp-pair-level, gated only)
                        if constexpr (kIsGated) {
                            const float2 wp_amax =
                                shared_storage.amax_reduction[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = fmaxf(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = fmaxf(amax_values[i].y, wp_amax.y);
                        }

                        // Calculate SF
                        const uint2 sf_exp = {math::get_ue8m0_sf_exp(amax_values[i].x),
                                              math::get_ue8m0_sf_exp(amax_values[i].y)};
                        const float2 sf_inv = {math::get_ue8m0_sf_inv<float>(sf_exp.x),
                                               math::get_ue8m0_sf_inv<float>(sf_exp.y)};

                        if constexpr (kIsGated) {
                            // Cast
                            const float2 upper = __fmul2_rn(activation_values[i][0], sf_inv);
                            const float2 lower = __fmul2_rn(activation_values[i][1], sf_inv);
                            const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));

                            // STSM (64B swizzle for SwiGLU)
                            uint32_t row = lane_idx;
                            uint32_t col = warp_idx_in_wg;
                            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx])
                                + i * ATOM_M * L1_OUT_BLOCK_N
                                + row * L1_OUT_BLOCK_N
                                + (col ^ (row / 2)) * kNumBankGroupBytes;
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
                        } else {
                            // Cast 8 FP8 values per lane
                            const float2 v0 = __fmul2_rn(activation_values[i][0], sf_inv);
                            const float2 v1 = __fmul2_rn(activation_values[i][1], sf_inv);
                            const float2 v2 = __fmul2_rn(activation_values[i][2], sf_inv);
                            const float2 v3 = __fmul2_rn(activation_values[i][3], sf_inv);
                            const auto fp8_lo = __nv_fp8x4_e4m3(make_float4(v0.x, v0.y, v1.x, v1.y));
                            const auto fp8_hi = __nv_fp8x4_e4m3(make_float4(v2.x, v2.y, v3.x, v3.y));

                            // STSM (128B swizzle: 8 bank groups per row, 2 per warp)
                            const uint32_t row = lane_idx % 8;
                            const uint32_t col = warp_idx_in_wg * 2 + lane_idx / 8;
                            const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx])
                                + i * ATOM_M * L1_OUT_BLOCK_N
                                + row * L1_OUT_BLOCK_N
                                + (col ^ row) * kNumBankGroupBytes;
                            ptx::SM100_U8x8_STSM_T<__nv_fp8x4_e4m3>::copy(fp8_lo, fp8_hi, smem_ptr);
                        }

                        // Store SF to `buffer.l2_sf_buffer` as UE8M0 (MN-major layout)
                        // Gated: one warp per pair writes; non-gated: every warp owns a full 32-col SF group.
                        if ((not kIsGated or warp_idx_in_wg % 2 == 0) and lane_idx < 4) {
                            const uint32_t k_idx = kIsGated ? (n_block_idx * 2 + warp_idx_in_wg / 2)
                                                            : (n_block_idx * 4 + warp_idx_in_wg);
                            const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
                            const uint32_t mn_stride = (task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens) * sizeof(uint32_t);
                            const auto sf_base_ptr = task_info.is_shared() ?
                                buffer.shared_l2_sf_buffer.get_base_ptr<uint8_t>() : buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                            // NOTES: consecutive tokens (t, t + 1) are in the same 32-group, so `sf_idx` differs by 4
                            // NOTES: originally there was:
                            //   - `const uint32_t token_idx_in_expert = task_info.m_block_idx * BLOCK_M + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2
                            //   - `task_info.pool_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_expert)`
                            // We find out that
                            //   1. `task_info.m_block_idx * BLOCK_M` mod `BLOCK_M` is 0, and `epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2` is always < `BLOCK_M`, so we can put `task_info.m_block_idx * BLOCK_M` outside
                            //   2. `lane_idx * 2` controls the lowest 3 bit of `token_idx_in_expert`, and `transform_sf_token_idx` is a bitwise-independent transformation if the input is less than `BLOCK_M`, so we can put `lane_idx * 2` outside
                            // This reduce the number of computation instructions.
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_token_idx = block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            const auto sf_addr = k_uint_idx * mn_stride + sf_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_exp.x);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_exp.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        const auto tensor_map_l1_output_ptr = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            tensor_map_l1_output_ptr,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        ptx::red_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
                }
                __syncwarp();
                }  // end else (not kL1OnlySparse)
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (not task_info.is_shared()) {
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        ptx::red_add(
                            workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                    }
                    __syncwarp();
                }

                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::TokenSrcMetadata cached_src_metadata[kNumRowsPerWarp];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared() ?
                                layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                                allt_head ? layout::TokenSrcMetadata(sym_buffer.rank_idx, m_idx_in_block,
                                    allt_slot(m_idx_in_block, task_info.local_expert_idx)) :
                                *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];
                        // An absent route must never overwrite any v11 slot,
                        // including the shared expert slot at kNumTopk.
                        if (allt_head and not task_info.is_shared() and dst_topk_idx == kNumTopk)
                            continue;

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;

                        // Accumulate per-route (and optional shared) BF16 sum-of-squares for post-expert RMSNorm in combine.
                        if constexpr (kWithPostExpertNorm) {
                            const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                            float partial = 0.0f;
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++ q) {
                                const float2 vf = __bfloat1622float2(bf_pairs[q]);
                                partial = __fmaf_rn(vf.x, vf.x, partial);
                                partial = __fmaf_rn(vf.y, vf.y, partial);
                            }
                            // 16-lane half-warp mask: the valid_m break can retire the other half-warp.
                            const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16u));
                            #pragma unroll
                            for (uint32_t d = 1; d < 16; d <<= 1)
                                partial += __shfl_xor_sync(row_mask, partial, d);
                            if ((lane_idx & 15u) == 0u) {
                                atomicAdd(buffer.get_post_norm_sum_sq_ptr(pn_buf, dst_token_idx, dst_topk_idx), partial);
                            }
                        }
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // 1, 2, or 4 chunks based on SMEM and register budget (4 chunks required at H=8192).
        constexpr uint32_t kNumChunks =
            (kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer) ? 1u :
            (kHidden % 2 == 0 and kNumChunkSlots * kNumEpilogueWarps * (kNumHiddenBytes / 2) <= kNumReusableSmemBytes and (kHidden / 2) <= 32 * kNumMaxRegistersForBuffer) ? 2u : 4u;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");

        // Verify combined shared memory budget at runtime
        DG_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= kNumReusableSmemBytes);

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        // Peers' grid indices for tagging their combine readiness; the load overlaps with the grid sync
        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");
        uint64_t peer_grid_idx = 0;
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            peer_grid_idx = *workspace.get_peer_grid_idx_ptr(epilogue_thread_idx);

        // W6 peer3 fold: has[0..63] -> cold mask, read before the grid sync (SM 0 resets has[] after it)
        uint64_t w6p3_mask = 0;
        bool w6p3_armed = false;
        if constexpr (kNumRanks == 1) {
            __syncwarp();
            if (w6p3_ctl->seg != 0) {
                const int h0 = w6p3::ld_volatile_s8(w6p3_ctl->has + lane_idx);
                const int h1 = w6p3::ld_volatile_s8(w6p3_ctl->has + 32 + lane_idx);
                w6p3_armed = __shfl_sync(0xffffffffu, h0, 0) != -1;
                w6p3_mask = static_cast<uint64_t>(__ballot_sync(0xffffffffu, h0 == 1)) |
                            (static_cast<uint64_t>(__ballot_sync(0xffffffffu, h1 == 1)) << 32);
            }
        }

        // W6 v11: every CTA reads skip_combine before the grid sync (SM 0 clears it after); the producer (W4's router)
        // stores 1 before the launch, ordered by this kernel's griddepcontrol.wait
        const bool w6c11_skip = kNumRanks == 1 and not w6p3_armed and w6p3::ld_volatile_u32(&w6c11->skip_combine) == 1u;

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::st_rel_sys(sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx), peer_grid_idx);

        // W6 peer3 fold done hint: tell this SM's polling dispatch lane that the epilogue has arrived
        const bool w6p3_hint = w6p3_armed and w6p3_ctl->hint != 0;
        if (w6p3_hint and epilogue_thread_idx == 0)
            *reinterpret_cast<volatile uint64_t*>(w6p3_smem) = ptx::get_grid_idx();

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        const uint32_t w6p3_seen = w6p3_hint ? reinterpret_cast<volatile uint32_t*>(w6p3_smem)[2] : 0u;

        // W6 v11: self-clear skip_combine (every CTA read it before the grid sync) and export the slot layout
        if (sm_idx == 0 and epilogue_thread_idx == 0) {
            // Dynamic indirection RCU exit: all CTAs have completed weight reads before the grid sync above.
            if (drp_indir) {
                const uint64_t epoch_addr = reinterpret_cast<const uint64_t*>(cumulative_local_expert_recv_stats)[6];
                if (epoch_addr != 0ull) {
                    uint32_t old_ep;
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(old_ep) : "l"(epoch_addr) : "memory");
                }
            }
            // dsv41 R1: every CTA passed its wait before the grid sync: re-arm the flag for the next call, and wait
            // for the router grid's completion here (long done) so this grid still completes after its producer
            if (r1_flag) {
                w6c11->ready = 0u;
                cudaGridDependencySynchronize();
            }
            w6c11->skip_combine = 0u;
            w6c11->slot_base = reinterpret_cast<unsigned long long>(
                buffer.combine_token_buffer.get_rank_buffer(0).get_data_buffer(0).get_base_ptr());
            w6c11->slot_stride = buffer.combine_token_buffer.get_num_bytes_per_rank();
            w6c11->token_stride = kNumHiddenBytes;
            w6c11->magic = w6p3::kC11Magic;
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        const auto grid_idx = ptx::get_grid_idx() + 1;
        if constexpr (kL1OnlySparse) {
            // L1-only sparse mode skips the L2 combine loop; dependent sparse down_proj kernel runs next.
        } else if constexpr (kNumRanks == 1) {
            // W6 lane-parallel combine (tools/megamoe_fast_combine_patch.py)
            constexpr uint32_t kPieceChannels = 128;
            constexpr uint32_t kNumPieces = kHidden / kPieceChannels;
            constexpr uint32_t kNumSlots = kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u);
            DG_STATIC_ASSERT(kNumPieces * kPieceChannels == kHidden, "fast combine: hidden must be a multiple of 128");
            const char* const w6p3_seg = reinterpret_cast<const char*>(w6p3_ctl->seg);
            const uint32_t w6p3_off_out = w6p3_armed ? w6p3_ctl->off_out : 0u;
            // seen: this SM's dispatch lane observed the acknowledgement (acquire), ordered by the cleanup barrier
            bool w6p3_waited = w6p3_seen != 0u, w6p3_ok = w6p3_seen == 1u;
            // dsv41 S93: the lane-parallel combine below pays ~2,000 cycles of latency per (token, 128-channel piece): at
            // prefill sizes that serial chain was 17-20% of the call (~1.2 TB/s). Large calls give each warp whole tokens:
            // routing read and readiness checked once, 16-byte loads of every slot for 2 x 512 bytes in flight. Same
            // per-channel slot order, so the output is bit-identical.
            if (num_tokens > 64 and not w6p3_armed) {
                constexpr uint32_t kNumStepBytes = 32 * 16;
                constexpr uint32_t kNumSteps = kNumHiddenBytes / kNumStepBytes;
                constexpr uint32_t kUnroll = 2;
                DG_STATIC_ASSERT(kNumHiddenBytes % (kNumStepBytes * kUnroll) == 0, "Invalid fast combine step");
                if (not w6c11_skip) {
                    const auto ready_ptr = workspace.get_combine_ready_grid_idx_ptr(0);
                    comm::wait_until([&]() { return __all_sync(0xffffffff, ptx::ld_acq_sys(ready_ptr) == grid_idx); },
                                     [&]() { printf("DeepGEMM combine peers timeout: rank=%u\n", sym_buffer.rank_idx); });
                }
                for (uint32_t token_idx = epilogue_warp_idx * kNumSMs + sm_idx; not w6c11_skip and token_idx < num_tokens;
                     token_idx += kNumSMs * kNumEpilogueWarps) {
                    const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                        static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                        (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
                    const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
                    float slot_inv_rms = 1.0f;
                    float slot_weight = 1.0f;
                    if constexpr (kWithPostExpertNorm) {
                        if (lane_idx < kNumSlots and ((total_mask >> lane_idx) & 1u)) {
                            const float sum_sq = *buffer.get_post_norm_sum_sq_ptr(pn_buf, token_idx, lane_idx);
                            slot_inv_rms = rsqrtf(sum_sq / static_cast<float>(kHidden) + post_norm_eps);
                            slot_weight = (lane_idx < kNumTopk)
                                ? __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() + token_idx * kNumTopk + lane_idx)
                                : 1.0f;
                        }
                    }
                    #pragma unroll 1
                    for (uint32_t step = 0; step < kNumSteps; step += kUnroll) {
                        uint4 v[kUnroll][kNumSlots];
                        #pragma unroll
                        for (uint32_t u = 0; u < kUnroll; ++ u) {
                            const uint32_t byte_off = (step + u) * kNumStepBytes + lane_idx * 16u;
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumSlots; ++ k) {
                                v[u][k] = make_uint4(0u, 0u, 0u, 0u);
                                if ((total_mask >> k) & 1u) {
                                    const auto src = math::advance_ptr<uint8_t>(
                                        buffer.combine_token_buffer.get_rank_buffer(k).get_data_buffer(token_idx).get_base_ptr(), byte_off);
                                    v[u][k] = __ldcg(reinterpret_cast<const uint4*>(src));
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t u = 0; u < kUnroll; ++ u) {
                            const uint32_t elem_off = ((step + u) * kNumStepBytes + lane_idx * 16u) / 2u;
                            float2 r[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
                            #pragma unroll
                            for (uint32_t order = 0; order < kNumSlots; ++ order) {
                                const uint32_t k = kSharedFirst && kHasShared ?
                                    (order == 0 ? kNumTopk : order - 1) : order;
                                if ((total_mask >> k) & 1u) {
                                    const auto bf = reinterpret_cast<const nv_bfloat162*>(&v[u][k]);
                                    if constexpr (kWithPostExpertNorm) {
                                        const int expert_id = (k < kNumTopk)
                                            ? __shfl_sync(0xffffffffu, stored_topk_slot_idx, k)
                                            : static_cast<int>(kNumExpertsPerRank);
                                        const float inv_rms_k = __shfl_sync(0xffffffffu, slot_inv_rms, k);
                                        const float weight_k = __shfl_sync(0xffffffffu, slot_weight, k);
                                        const float* const scale_ptr = post_expert_norm_weight +
                                            static_cast<size_t>(expert_id) * kHidden + elem_off;
                                        #pragma unroll
                                        for (uint32_t l = 0; l < 4; ++ l) {
                                            const float2 vf = __bfloat1622float2(bf[l]);
                                            const float2 sc = __ldg(reinterpret_cast<const float2*>(scale_ptr + l * 2));
                                            const float2 normed = __bfloat1622float2(__float22bfloat162_rn(
                                                make_float2(vf.x * inv_rms_k * sc.x, vf.y * inv_rms_k * sc.y)));
                                            r[l].x = __fmaf_rn(normed.x, weight_k, r[l].x);
                                            r[l].y = __fmaf_rn(normed.y, weight_k, r[l].y);
                                        }
                                        continue;
                                    }
                                    #pragma unroll
                                    for (uint32_t l = 0; l < 4; ++ l)
                                        ptx::accumulate(r[l], bf[l]);
                                }
                            }
                            uint4 o;
                            auto ob = reinterpret_cast<nv_bfloat162*>(&o);
                            #pragma unroll
                            for (uint32_t l = 0; l < 4; ++ l)
                                ob[l] = __float22bfloat162_rn(r[l]);
                            *reinterpret_cast<uint4*>(math::advance_ptr<uint8_t>(
                                y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + (step + u) * kNumStepBytes + lane_idx * 16u)) = o;
                        }
                    }
                }
            } else
            for (uint32_t item = epilogue_warp_idx * kNumSMs + sm_idx; not w6c11_skip and item < num_tokens * kNumPieces;
                 item += kNumSMs * kNumEpilogueWarps) {
                const uint32_t token_idx = item / kNumPieces;
                const uint32_t piece = item % kNumPieces;
                // W6 peer3 fold: a cold token's first item in this warp waits for the RTX (no statistics)
                const bool w6p3_cold = w6p3_armed and token_idx < 64 and ((w6p3_mask >> token_idx) & 1ull);
                if (w6p3_cold and not w6p3_waited) {
                    uint32_t ok = 0;
                    if (lane_idx == 0)
                        ok = w6p3::wait_done(w6p3_seg, w6p3_ctl, w6p3::call_tag(w6p3_seg, w6p3_ctl), nullptr) ? 1u : 0u;
                    w6p3_ok = __shfl_sync(0xffffffffu, ok, 0) != 0;
                    w6p3_waited = true;
                    __syncwarp();  // orders lane 0's acquire before every lane's segment reads
                }
                const bool w6p3_add = w6p3_cold and w6p3_ok;
                const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                    (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
                const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
                const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
                const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                    is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                                 [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                float slot_inv_rms = 1.0f;
                float slot_weight = 1.0f;
                if constexpr (kWithPostExpertNorm) {
                    if (lane_idx < kNumSlots and ((total_mask >> lane_idx) & 1u)) {
                        const float sum_sq = *buffer.get_post_norm_sum_sq_ptr(pn_buf, token_idx, lane_idx);
                        slot_inv_rms = rsqrtf(sum_sq / static_cast<float>(kHidden) + post_norm_eps);
                        slot_weight = (lane_idx < kNumTopk)
                            ? __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() + token_idx * kNumTopk + lane_idx)
                            : 1.0f;
                    }
                }
                // all present slots' 4 channels of this lane in flight at once
                const uint32_t byte_off = piece * kPieceChannels * static_cast<uint32_t>(sizeof(nv_bfloat16)) + lane_idx * 8u;
                const uint32_t elem_off = byte_off / 2u;
                uint2 w6p3_out = make_uint2(0u, 0u);
                if (w6p3_add)
                    w6p3_out = w6p3::ld_volatile_v2(w6p3_seg + w6p3_off_out +
                                                    static_cast<uint64_t>(token_idx) * kNumHiddenBytes + byte_off);
                uint2 v[kNumSlots];
                #pragma unroll
                for (uint32_t k = 0; k < kNumSlots; ++ k) {
                    v[k] = make_uint2(0u, 0u);
                    if ((total_mask >> k) & 1u) {
                        const auto src = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(k).get_data_buffer(token_idx).get_base_ptr(), byte_off);
                        v[k] = __ldcg(reinterpret_cast<const uint2*>(src));
                    }
                }
                float2 r0 = {0.f, 0.f}, r1 = {0.f, 0.f};
                #pragma unroll
                for (uint32_t order = 0; order < kNumSlots; ++ order) {
                    const uint32_t k = kSharedFirst && kHasShared ?
                        (order == 0 ? kNumTopk : order - 1) : order;
                    if ((total_mask >> k) & 1u) {
                        if constexpr (kWithPostExpertNorm) {
                            const int expert_id = (k < kNumTopk)
                                ? __shfl_sync(0xffffffffu, stored_topk_slot_idx, k)
                                : static_cast<int>(kNumExpertsPerRank);
                            const float inv_rms_k = __shfl_sync(0xffffffffu, slot_inv_rms, k);
                            const float weight_k = __shfl_sync(0xffffffffu, slot_weight, k);
                            const float* const scale_ptr = post_expert_norm_weight +
                                static_cast<size_t>(expert_id) * kHidden + elem_off;
                            const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v[k].x));
                            const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&v[k].y));
                            const float2 sc0 = __ldg(reinterpret_cast<const float2*>(scale_ptr));
                            const float2 sc1 = __ldg(reinterpret_cast<const float2*>(scale_ptr + 2));
                            const float2 n0 = __bfloat1622float2(__float22bfloat162_rn(
                                make_float2(vf0.x * inv_rms_k * sc0.x, vf0.y * inv_rms_k * sc0.y)));
                            const float2 n1 = __bfloat1622float2(__float22bfloat162_rn(
                                make_float2(vf1.x * inv_rms_k * sc1.x, vf1.y * inv_rms_k * sc1.y)));
                            r0.x = __fmaf_rn(n0.x, weight_k, r0.x);
                            r0.y = __fmaf_rn(n0.y, weight_k, r0.y);
                            r1.x = __fmaf_rn(n1.x, weight_k, r1.x);
                            r1.y = __fmaf_rn(n1.y, weight_k, r1.y);
                            continue;
                        }
                        ptx::accumulate(r0, *reinterpret_cast<const nv_bfloat162*>(&v[k].x));
                        ptx::accumulate(r1, *reinterpret_cast<const nv_bfloat162*>(&v[k].y));
                    }
                }
                const nv_bfloat162 o0 = __float22bfloat162_rn(r0), o1 = __float22bfloat162_rn(r1);
                uint2 o;
                o.x = *reinterpret_cast<const uint32_t*>(&o0);
                o.y = *reinterpret_cast<const uint32_t*>(&o1);
                if (w6p3_add)
                    o = w6p3::add_bf16x4(o, w6p3_out);
                *reinterpret_cast<uint2*>(math::advance_ptr<uint8_t>(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + byte_off)) = o;
            }
        } else
        for (uint32_t token_chunk_idx = epilogue_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
            comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                             [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });

            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Move
                    const uint32_t slot_idx = kSharedFirst && (mask >> kNumTopk) ?
                        kNumTopk : __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(token_idx).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

            // Cast
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                uint4 casted;
                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                // Wait share memory release and write
                if (j == 0) {
                    ptx::tma_store_wait<0>();
                    __syncwarp();
                }
                ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                               casted.x, casted.y, casted.z, casted.w);
            }
            __syncwarp();

            // TMA store the token chunk
            if (cute::elect_one_sync()) {
                cute::tma_store_fence();
                ptx::tma_store_1d(
                    math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                    combine_store_buffer, kNumChunkBytes);
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
        if constexpr (kNumRanks > 1)
            ptx::tma_store_wait<0>();
        // Signal dependent kernels as soon as all y combine writes and metadata updates on this CTA are complete,
        // overlapping dispatch workspace cleanup and cluster teardown.
        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        if (epilogue_warp_idx == 0 and cute::elect_one_sync())
            cudaTriggerProgrammaticLaunchCompletion();
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
