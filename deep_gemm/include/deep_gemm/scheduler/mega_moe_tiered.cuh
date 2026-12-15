// Modified for Derpseek (2026): expert rows read from host memory, the host-row scheduling lane and
// bounded diagnostic waits. DeepGEMM (MIT, LICENSE.DeepGEMM) with ds41's changes (MIT, engine/LICENSE.ds41).
#pragma once

#include <cutlass/arch/barrier.h>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

// TODO: add MegaMoE namespace
namespace deep_gemm::sched::tiered {

// Derpseek diagnostics: a scheduler / dependency spin that lasts DRP_SPIN_NS reports its state and traps, long before
// DeepGEMM's own barrier timeout (300 s), so a served-engine hang names the wait that never ended
#ifndef DRP_SPIN_NS
#define DRP_SPIN_NS 2000000000ull
#endif
__device__ __forceinline__ uint64_t drp_now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Get minimal L1 warmup waves to ensure no L1 -> L2 deadlock
// constexpr func, no runtime overhead in kernel
CUTLASS_HOST_DEVICE constexpr
int get_num_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters) {
    // The first L2 wave may touch multiple M blocks; all their L1 N tasks must be issued first.
    const int num_first_l2_wave_m_blocks = math::constexpr_ceil_div(num_clusters, num_l2_n_clusters);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    // When each M block has more L1 tasks than L2 tasks, the interleaved schedule
    // leaves `(num_l1_pair_n_blocks - num_l2_pair_n_blocks)` extra L1 tasks behind
    // per M block. To avoid deadlock, no L2 task for an M block should be scheduled
    // before that block's L1 tasks have been issued. The last M block is the
    // bottleneck: it needs its own `num_l1_pair_n_blocks` L1 tasks, and the preceding
    // `num_total_m_blocks - 1` M blocks accumulate
    // `(num_total_m_blocks - 1) * (num_l1_pair_n_blocks - num_l2_pair_n_blocks)`
    // pending L1 tasks, so we issue them during the warmup phase. Add one extra
    // CTA-pair wave to cover partial-wave rounding.
    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        num_l1_n_clusters + (num_total_m_blocks - 1) * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    // TODO: may delay combine NVLink
    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

// Host-side ring capacity helper for the MegaMoE schedule.
CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden,
    const bool& is_gated = true) {
    constexpr int kMegaMoEBlockN = 128;
    constexpr int kNumCTAsPerCluster = 2;

    const int l1_shape_n = is_gated ? intermediate_hidden * 2 : intermediate_hidden;
    DG_UNIFIED_ASSERT(l1_shape_n % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    DG_UNIFIED_ASSERT(hidden % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    const int num_clusters = num_sms / kNumCTAsPerCluster;
    const int num_l1_n_clusters = l1_shape_n / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l2_n_clusters = hidden / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_min_l1_warmup_waves = get_num_l1_warmup_waves(
        num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters);
    const int num_l1_warmup_waves = cute::min(num_min_l1_warmup_waves, num_l1_waves);
    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    // Conservative closed-form bound for the L2/L1 alternating tail. If L1 advances faster in
    // M-block space (B1 < B2), live blocks can grow by about total_m_blocks * (B2 - B1) / B2.
    // Add one global-wave margin to cover partial waves / pipeline lag.
    // This is slightly larger than the tight bound, but cheaper and simpler.
    // TODO: refactor here
    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(
        num_clusters, cute::min(num_l1_n_clusters, num_l2_n_clusters));
    return cute::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

// Computation phase for the current block
enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2,
    SharedLinear1 = 3,
    SharedLinear2 = 4
};

template <bool kHasSharedExperts>
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint32_t m_block_idx;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& pair_n_block_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(m_block_idx),
        n_cluster_idx(pair_n_block_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }

    CUTLASS_DEVICE uint32_t is_shared() const {
        return kHasSharedExperts ? (block_phase > BlockPhase::Linear2) : false;
    }
};

DG_STATIC_ASSERT(sizeof(sched::tiered::TaskInfo<true>) == sizeof(sched::tiered::TaskInfo<false>), "Invalid layout");

#if defined(__CUDACC__) or defined(__CLION_IDE__)

// Each finished L1 N block toggles its bit in `l2_full_mask`, so L2 K blocks can start as soon as they are fed
// NOTES: the mask parity per ring generation relies on the ring capacity, see `get_num_max_live_pool_blocks`
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, bool kIsGated = true>
struct L2KBlockDependency {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kL1OutBlockN = kIsGated ? (BLOCK_N / 2) : BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / kL1OutBlockN;
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
    DG_STATIC_ASSERT(BLOCK_K % kL1OutBlockN == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx):
        mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }

    // Re-read the mask only when the K block is not fed yet
    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        uint64_t t0 = 0;
        while (pending_mask & k_block_mask) {
            pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
            if (t0 == 0) t0 = drp_now();
            else if (drp_now() - t0 > DRP_SPIN_NS) {
                printf("DERPSEEK MegaMoE stuck: L2 k-block %u waits for its L1 N blocks, block %u, pending %llx, mask %llx\n",
                       k_block_idx, blockIdx.x, (unsigned long long) pending_mask, (unsigned long long) k_block_mask);
                asm volatile("trap;");
            }
        }
    }
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks,
          uint32_t kNumSharedExperts = 0,
          bool kL1Only = false,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2>
struct MegaMoEScheduler {
    static constexpr bool kHasShared = kNumSharedExperts > 0;
    static constexpr uint32_t SHARED_L1_SHAPE_N = L1_SHAPE_N * kNumSharedExperts;
    static constexpr uint32_t SHARED_L1_SHAPE_K = L1_SHAPE_K;
    static constexpr uint32_t SHARED_L2_SHAPE_N = L2_SHAPE_N;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    using task_info_t = TaskInfo<kHasShared>;

    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");

    // Workspace
    const layout::Workspace& workspace;

    // Scheduler configs
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    // Pre-cached per-expert token counts.
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count.
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t num_total_m_blocks = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    CUTLASS_DEVICE explicit MegaMoEScheduler(const layout::Workspace& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE MegaMoEScheduler(const layout::Workspace& workspace,
                                    Barrier* task_info_full_barriers,
                                    Barrier* task_info_empty_barriers,
                                    task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        DG_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        task_info = task_infos[sched_stage_idx];
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        // Complete metadata reads before the scheduler can overwrite this slot.
        ptx::fence_acq_rel_cta();
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {
        return get_pool_block_offset(kNumExpertsPerRank);
    }

    // MEGAMOE_FAST_DISPATCH: per-expert counts in this CTA's shared memory and their ready flag (dsv41 E1: a separate
    // pointer; it was counts[kNumExpertsPerRank], which exists only as alignment padding when kNumExperts % 256 != 0)
    const volatile uint32_t* fd_counts = nullptr;
    // dsv41 R1: the router's ready word (null: griddepcontrol.wait as before) and the fallback counter
    const uint32_t* r1_ready = nullptr;
    uint32_t* r1_fallbacks = nullptr;
    CUTLASS_DEVICE void use_r1(const uint32_t* ready, uint32_t* fallbacks) {
        r1_ready = ready;
        r1_fallbacks = fallbacks;
    }
    CUTLASS_DEVICE void dependency_wait() {
        if (r1_ready != nullptr) {
            uint32_t ok = 1u;
            if ((threadIdx.x & 31u) == 0u) {
                uint64_t t0, t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                while (true) {
                    uint32_t v;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(r1_ready) : "memory");
                    if (v != 0u) break;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t - t0 > 2000000ull) { ok = 0u; atomicAdd(r1_fallbacks, 1u); break; }
                    __nanosleep(200);
                }
            }
            __syncwarp();
            if (__shfl_sync(0xffffffffu, ok, 0) != 0u) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                return;
            }
        }
        cudaGridDependencySynchronize();
    }
    const volatile uint32_t* fd_ready = nullptr;
    CUTLASS_DEVICE void use_local_counts(const uint32_t* counts, const uint32_t* ready) {
        fd_counts = counts;
        fd_ready = ready;
    }

    // Derpseek host lane: cold C2C experts (slot == -1 under DRPI, or expert_idx < drp_num_host under DRPS)
    // are claimed exclusively by the last drp_lane clusters starting at t = 0 (Linear1 then Linear2), while
    // HBM + compact-staged experts run concurrently on the remaining clusters. Lane clusters join HBM work
    // once all cold C2C tasks are claimed. Only in L1-first fast-dispatch calls without ring wrap.
    DG_STATIC_ASSERT(kNumExpertsPerLane <= 32, "Too many experts per lane for cold-expert bitmask");
    static constexpr uint32_t kColdExpertBit = 0x80000000u;
    uint32_t drp_num_host = 0;
    uint32_t* drp_cnt1 = nullptr;          // host L1 claims; zeroed with the stock counters
    uint32_t* drp_cnt2 = nullptr;          // host L2 claims; zeroed with the stock counters
    const int32_t* drp_slot_map = nullptr; // DRPI active_slot_map (null for DRPS / stock)
    const int32_t* drp_smem_slot_map = nullptr; // SMEM mirror populated by dispatch warps
    Barrier* drp_slot_barrier = nullptr;
    bool drp_is_lane = false;
    uint32_t drp_h1 = 0, drp_h2 = 0;       // host L1 / L2 task counts of this call (0: lane off)
    uint32_t drp_hbm_blocks = 0;           // HBM + compact-staged M-blocks when host lane is active
    uint32_t drp_state = 2;                // 0 host L1, 1 host L2, 2 HBM tasks
    uint32_t drp_lane_n = 0;               // lane clusters
    bool drp_host_done = true;             // all host L1/L2 tasks drained by this cluster
    bool drp_hbm_done = false;             // all HBM L1/L2 tasks drained by this cluster
    CUTLASS_DEVICE void use_host_lane(const uint32_t num_host, uint32_t* cnt1, uint32_t* cnt2,
                                      const bool is_lane, const uint32_t lane_n,
                                      const int32_t* slot_map = nullptr,
                                      const int32_t* smem_slot_map = nullptr,
                                      Barrier* slot_barrier = nullptr) {
        drp_num_host = num_host;
        drp_cnt1 = cnt1;
        drp_cnt2 = cnt2;
        drp_is_lane = is_lane;
        drp_lane_n = lane_n;
        drp_slot_map = slot_map;
        drp_smem_slot_map = smem_slot_map;
        drp_slot_barrier = slot_barrier;
    }

    // Optional output pointer for total active M-blocks (written by blockIdx.x == 0 lane 0 when kL1Only).
    int32_t* sparse_num_blocks_ptr = nullptr;
    CUTLASS_DEVICE void use_sparse_num_blocks(int32_t* ptr) {
        sparse_num_blocks_ptr = ptr;
    }

    // Fair first wave (fast-dispatch calls): shared task totals and count of valid publishes by this scheduler.
    // Routed HBM L1/L2 totals are derived directly from drp_hbm_blocks (drp_hbm_blocks * kNumL1Clusters / kNumL2Clusters).
    uint32_t fair_published = 0;
    bool fair_on = false;
    uint32_t fair_s1 = 0, fair_s2 = 0;
    CUTLASS_DEVICE uint32_t fair_claimed() const {
        // Derpseek host lane: only HBM and shared claims count. Host tasks are claimable by the lane clusters alone, so
        // a first wave that waited for them could never fill (a call with 7 host blocks of 8 deadlocked here)
        return cute::min(ptx::ld_volatile(workspace.get_shared_l1_task_count_ptr()), fair_s1) +
               cute::min(ptx::ld_volatile(workspace.get_shared_l2_task_count_ptr()), fair_s2) +
               cute::min(ptx::ld_volatile(workspace.get_l1_task_count_ptr()), drp_hbm_blocks * kNumL1Clusters) +
               (kL1Only ? 0u : cute::min(ptx::ld_volatile(workspace.get_l2_task_count_ptr()), drp_hbm_blocks * kNumL2Clusters));
    }
    // Before a claim: the second one waits until every cluster has one task (or all tasks are taken)
    CUTLASS_DEVICE void fair_gate() {
        if (not fair_on or fair_published != 1)
            return;
        fair_on = false;
        // Derpseek host lane: with host tasks in this call the lane clusters are not gated, and the fair wave is the
        // other clusters over the HBM and shared tasks they can claim
        const bool drp_active = drp_h1 != 0;
        if (drp_active and drp_is_lane)
            return;
        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u);
        const uint32_t target = cute::min(
            fair_clusters,
            fair_s1 + fair_s2 + drp_hbm_blocks * (kNumL1Clusters + (kL1Only ? 0u : kNumL2Clusters)));
        const uint64_t t0 = drp_now();
        while (fair_claimed() < target) {
            if (drp_now() - t0 > DRP_SPIN_NS) {
                if (ptx::get_lane_idx() == 0)
                    printf("DERPSEEK MegaMoE stuck in fair_gate: block %u target %u claimed %u (s1 %u/%u s2 %u/%u l1 %u/%u "
                           "l2 %u/%u host %u/%u %u/%u) lane %d state %u blocks %u\n", blockIdx.x, target, fair_claimed(),
                           ptx::ld_volatile(workspace.get_shared_l1_task_count_ptr()), fair_s1,
                           ptx::ld_volatile(workspace.get_shared_l2_task_count_ptr()), fair_s2,
                           ptx::ld_volatile(workspace.get_l1_task_count_ptr()), drp_hbm_blocks * kNumL1Clusters,
                           ptx::ld_volatile(workspace.get_l2_task_count_ptr()), drp_hbm_blocks * kNumL2Clusters,
                           drp_cnt1 ? ptx::ld_volatile(drp_cnt1) : 0u, drp_h1, drp_cnt2 ? ptx::ld_volatile(drp_cnt2) : 0u, drp_h2,
                           (int) drp_is_lane, drp_state, num_total_m_blocks);
                asm volatile("trap;");
            }
        }
    }

    CUTLASS_DEVICE void fetch_expert_recv_count(const bool counts_ready = false, const bool setup_host_lane = false) {
        if (fd_counts != nullptr) {
            if (not counts_ready) {
                const uint64_t t0 = drp_now();
                while (*fd_ready == 0) {
                    if (drp_now() - t0 > DRP_SPIN_NS) {
                        if (ptx::get_lane_idx() == 0)
                            printf("DERPSEEK MegaMoE stuck waiting for the fast-dispatch counts: block %u\n", blockIdx.x);
                        asm volatile("trap;");
                    }
                }
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const auto expert_idx = i * 32 + ptx::get_lane_idx();
                stored_num_tokens_per_expert[i] = expert_idx < kNumExpertsPerRank ? fd_counts[expert_idx] : 0u;
            }
        } else {
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
        }
        __syncwarp();

        num_total_m_blocks = get_num_total_pool_blocks();
        if constexpr (kL1Only) {
            if (blockIdx.x == 0 and ptx::get_lane_idx() == 0 and sparse_num_blocks_ptr != nullptr) {
                const int32_t packed_nb = static_cast<int32_t>(num_total_m_blocks + 1u);
                asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(sparse_num_blocks_ptr), "r"(packed_nb) : "memory");
            }
        }
        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, kNumSMs / 2);
        const uint32_t min_l1_warmup_waves = get_num_l1_warmup_waves(
            num_total_m_blocks, kNumSMs / 2, kNumL1Clusters, kNumL2Clusters);
        num_sched_l1_waves = cute::min(min_l1_warmup_waves, num_total_l1_waves);
        // W6 L1-first (single-rank, no ring wrap): all HBM L1 claims before any HBM L2 claim.
        // Use task count (not cluster-total waves) so reduced HBM cluster count with host lane active cannot fall through early.
        if (kNumRanks == 1 and num_total_m_blocks <= kNumRingBlocks)
            num_sched_l1_waves = num_total_l1_tasks;

        drp_h1 = drp_h2 = 0;
        drp_hbm_blocks = num_total_m_blocks;
        drp_state = 2;
        drp_host_done = true;
        drp_hbm_done = false;
        if (setup_host_lane and drp_cnt1 != nullptr and drp_cnt2 != nullptr and
            kNumRanks == 1 and num_total_m_blocks <= kNumRingBlocks and
            (drp_smem_slot_map != nullptr or drp_slot_map != nullptr or drp_num_host != 0)) {
            if (drp_smem_slot_map != nullptr and drp_slot_barrier != nullptr)
                drp_slot_barrier->wait(0);
            uint32_t cold_blocks = 0;
            const uint32_t lane_idx = ptx::get_lane_idx();
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t expert_idx = i * 32 + lane_idx;
                const uint32_t tok = stored_num_tokens_per_expert[i] & ~kColdExpertBit;
                bool is_cold = false;
                if (expert_idx < kNumExpertsPerRank and tok > 0u) {
                    if (drp_smem_slot_map != nullptr) {
                        // Dispatch warps already materialized active_slot_map into CTA SMEM after dep_wait.
                        is_cold = (drp_smem_slot_map[expert_idx] == -1);
                    } else if (drp_slot_map != nullptr) {
                        int32_t mapped_slot = -1;
                        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                                     : "=r"(mapped_slot)
                                     : "l"(drp_slot_map + expert_idx)
                                     : "memory");
                        // Under DRPI, slot == -1 is NVLink-C2C cold; >= 0 is HBM and <= -2 is compact-HBM-staged.
                        is_cold = (mapped_slot == -1);
                    } else {
                        is_cold = (expert_idx < drp_num_host);
                    }
                }
                stored_num_tokens_per_expert[i] = is_cold ? (tok | kColdExpertBit) : tok;
                if (is_cold)
                    cold_blocks += math::ceil_div(tok, BLOCK_M);
            }
            const uint32_t host_blocks = __reduce_add_sync(0xffffffff, cold_blocks);
            if (host_blocks != 0 and drp_lane_n != 0) {
                drp_h1 = host_blocks * kNumL1Clusters;
                drp_h2 = kL1Only ? 0u : (host_blocks * kNumL2Clusters);
                drp_hbm_blocks = num_total_m_blocks - host_blocks;
                drp_state = drp_is_lane ? 0u : 2u;
                drp_host_done = false;
            } else {
                // Zero cold C2C blocks: release all lane clusters and keep single-pass unfiltered scheduling.
                drp_lane_n = 0u;
                drp_is_lane = false;
            }
        }
    }

    template <bool kHasFilter>
    CUTLASS_DEVICE task_info_t create_task_impl(const BlockPhase& block_phase,
                                                const uint32_t& task_idx,
                                                const uint32_t& num_clusters,
                                                const uint32_t& shape_n,
                                                const uint32_t& shape_k,
                                                const int filter_mode = -1) const {
        const uint32_t lane_idx = ptx::get_lane_idx();
        const uint32_t m_block_idx = task_idx / num_clusters;
        const uint32_t n_cluster_idx = task_idx % num_clusters;

        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        uint32_t filtered_block_offset = 0;
        uint32_t canonical_block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task falls in the expert (while keeping canonical pool_block_idx)
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t raw = stored_num_tokens_per_expert[i];
            const bool is_cold = kHasFilter and ((raw & kColdExpertBit) != 0u);
            const uint32_t num_tokens = kHasFilter ? (raw & ~kColdExpertBit) : raw;
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const bool matches = (not kHasFilter) or (filter_mode < 0) or (is_cold == (filter_mode > 0));
            const uint32_t filtered_m_blocks = matches ? num_m_blocks : 0u;

            const uint32_t inclusive_filtered = math::warp_inclusive_sum(filtered_m_blocks, lane_idx);
            const uint32_t inclusive_canonical = (not kHasFilter or filter_mode < 0)
                ? inclusive_filtered
                : math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_filtered_offset = filtered_block_offset + inclusive_filtered - filtered_m_blocks;
            const uint32_t lane_canonical_offset = canonical_block_offset + inclusive_canonical - num_m_blocks;

            const bool is_owner = expert_idx < kNumExpertsPerRank and matches and
                m_block_idx >= lane_filtered_offset and m_block_idx < lane_filtered_offset + filtered_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange the expert info
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_filtered_offset;
                const uint32_t owner_pool_block_idx = lane_canonical_offset + owner_m_block_idx;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.pool_block_idx = ptx::exchange(owner_pool_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            filtered_block_offset += ptx::exchange(inclusive_filtered, 31);
            canonical_block_offset += ptx::exchange(inclusive_canonical, 31);
        }
        return result;
    }

    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                           const uint32_t& task_idx,
                                           const uint32_t& num_clusters,
                                           const uint32_t& shape_n,
                                           const uint32_t& shape_k,
                                           const int filter_mode = -1) const {
        return filter_mode < 0
            ? create_task_impl<false>(block_phase, task_idx, num_clusters, shape_n, shape_k, -1)
            : create_task_impl<true>(block_phase, task_idx, num_clusters, shape_n, shape_k, filter_mode);
    }

    static CUTLASS_DEVICE uint32_t get_next_task_idx(const uint32_t* global_task_count_ptr) {
        uint32_t result = 0;
        if (cute::elect_one_sync())
            result = ptx::atomic_add(global_task_count_ptr, 1u);
        return ptx::exchange(result, 0);
    }

    CUTLASS_DEVICE task_info_t get_next_task() {
        BlockPhase chosen_phase = BlockPhase::None;
        uint32_t chosen_task_idx = 0;
        uint32_t chosen_num_clusters = 0;
        uint32_t chosen_shape_n = 0;
        uint32_t chosen_shape_k = 0;
        int chosen_filter = -1;
        bool need_l2_wait = false;

        while (chosen_phase == BlockPhase::None) {
            if (drp_h1 != 0 and drp_state < 2) {
                if (drp_state == 0) {
                    const uint32_t idx = get_next_task_idx(drp_cnt1);
                    if (idx < drp_h1) {
                        chosen_phase = BlockPhase::Linear1;
                        chosen_task_idx = idx;
                        chosen_num_clusters = kNumL1Clusters;
                        chosen_shape_n = L1_SHAPE_N;
                        chosen_shape_k = L1_SHAPE_K;
                        chosen_filter = 1;
                        break;
                    }
                    if constexpr (kL1Only) {
                        drp_host_done = true;
                        drp_state = 2;
                    } else {
                        drp_state = 1;
                    }
                }
                if constexpr (not kL1Only) {
                    if (drp_state == 1) {
                        // Every cold L1 task is claimed by now (drp_cnt1 drained), so cold L2 starts immediately without
                        // waiting for HBM L1 waves; each L2 K-block still waits on L2KBlockDependency in the consumer warp.
                        const uint32_t idx = get_next_task_idx(drp_cnt2);
                        if (idx < drp_h2) {
                            chosen_phase = BlockPhase::Linear2;
                            chosen_task_idx = idx;
                            chosen_num_clusters = kNumL2Clusters;
                            chosen_shape_n = L2_SHAPE_N;
                            chosen_shape_k = L2_SHAPE_K;
                            chosen_filter = 1;
                            break;
                        }
                        drp_host_done = true;
                        drp_state = 2;
                    }
                }
            }
            if (drp_hbm_done)
                return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
            const int hbm_filter = (drp_h1 != 0) ? 0 : -1;
            if constexpr (kL1Only) {
                const uint32_t l1_task_idx = get_next_task_idx(workspace.get_l1_task_count_ptr());
                if (l1_task_idx >= drp_hbm_blocks * kNumL1Clusters) {
                    drp_hbm_done = true;
                    if (not drp_host_done) {
                        drp_state = 0;
                        continue;
                    }
                    return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
                }
                chosen_phase = BlockPhase::Linear1;
                chosen_task_idx = l1_task_idx;
                chosen_num_clusters = kNumL1Clusters;
                chosen_shape_n = L1_SHAPE_N;
                chosen_shape_k = L1_SHAPE_K;
                chosen_filter = hbm_filter;
                break;
            } else {
                while (true) {
                    if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                        // One local L1 task per scheduler; globally this is one CTA-pair wave.
                        -- num_sched_l1_waves;

                        // No more HBM L1 tasks
                        const uint32_t l1_task_idx = get_next_task_idx(workspace.get_l1_task_count_ptr());
                        if (l1_task_idx >= drp_hbm_blocks * kNumL1Clusters) {
                            num_sched_l1_waves = kNumSchedL1WavesDone;
                            continue;
                        }

                        chosen_phase = BlockPhase::Linear1;
                        chosen_task_idx = l1_task_idx;
                        chosen_num_clusters = kNumL1Clusters;
                        chosen_shape_n = L1_SHAPE_N;
                        chosen_shape_k = L1_SHAPE_K;
                        chosen_filter = hbm_filter;
                        break;
                    } else {
                        const uint32_t l2_task_idx = get_next_task_idx(workspace.get_l2_task_count_ptr());
                        if (l2_task_idx >= drp_hbm_blocks * kNumL2Clusters) {
                            drp_hbm_done = true;
                            if (not drp_host_done) {
                                drp_state = 0;
                                break;
                            }
                            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
                        }

                        // The next task should be L1
                        if (num_sched_l1_waves != kNumSchedL1WavesDone)
                            num_sched_l1_waves = 1;

                        chosen_phase = BlockPhase::Linear2;
                        chosen_task_idx = l2_task_idx;
                        chosen_num_clusters = kNumL2Clusters;
                        chosen_shape_n = L2_SHAPE_N;
                        chosen_shape_k = L2_SHAPE_K;
                        chosen_filter = hbm_filter;
                        need_l2_wait = true;
                        break;
                    }
                }
            }
        }

        auto task_info = drp_h1 == 0
            ? create_task_impl<false>(
                chosen_phase, chosen_task_idx, chosen_num_clusters, chosen_shape_n, chosen_shape_k, -1)
            : create_task_impl<true>(
                chosen_phase, chosen_task_idx, chosen_num_clusters, chosen_shape_n, chosen_shape_k, chosen_filter);
        if (need_l2_wait) {
            // Wait until all required HBM L1 tasks for this HBM block index are claimed
            const uint32_t hbm_block_idx = chosen_task_idx / kNumL2Clusters;
            const auto num_required_l1_tasks = (hbm_block_idx + 1) * kNumL1Clusters;
            const uint64_t t0 = drp_now();
            while (ptx::ld_volatile(workspace.get_l1_task_count_ptr()) < num_required_l1_tasks) {
                if (drp_now() - t0 > DRP_SPIN_NS) {
                    if (ptx::get_lane_idx() == 0)
                        printf("DERPSEEK MegaMoE stuck in the L2 claim-order wait: block %u pool block %u hbm block %u needs %u L1 "
                               "claims, have %u (h1 %u h2 %u hbm_blocks %u blocks %u waves %u lane %d state %u host claims %u %u)\n",
                               blockIdx.x, task_info.pool_block_idx, hbm_block_idx, num_required_l1_tasks,
                               ptx::ld_volatile(workspace.get_l1_task_count_ptr()), drp_h1, drp_h2, drp_hbm_blocks, num_total_m_blocks,
                               num_sched_l1_waves, (int) drp_is_lane, drp_state,
                               drp_cnt1 ? ptx::ld_volatile(drp_cnt1) : 0u, drp_cnt2 ? ptx::ld_volatile(drp_cnt2) : 0u);
                    asm volatile("trap;");
                }
            }
        }
        return task_info;
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    template <BlockPhase kBlockPhase, uint32_t kShapeN, uint32_t kShapeK>
    CUTLASS_DEVICE void shared_mainloop(const uint32_t& num_tokens, const uint32_t& lane_idx, const uint32_t* task_count_ptr) {
        constexpr uint32_t kNumNClusters = kShapeN / BLOCK_N / 2;
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        const uint32_t num_tasks = num_m_blocks * kNumNClusters;
        while (true) {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);

            // Use dynamic scheduling to reduce tailing across shared L1/L2 tile shapes.
            fair_gate();
            const uint32_t task_idx = get_next_task_idx(task_count_ptr);
            if (task_idx >= num_tasks)
                break;
            const uint32_t m_block_idx = task_idx / kNumNClusters;
            const uint32_t n_cluster_idx = task_idx % kNumNClusters;
            const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
            publish_task(task_info_t(kBlockPhase, 0, m_block_idx, n_cluster_idx, m_block_idx, valid_m, kShapeN, kShapeK), lane_idx);
            ++ fair_published;
        }
    }

    CUTLASS_DEVICE void mainloop(const uint32_t& num_tokens) {
        const auto lane_idx = ptx::get_lane_idx();

        // Shared L2 tasks go before the routed tasks if one wave fits the dispatch gap, else at the tail
        constexpr uint32_t kNumSharedL2Clusters = SHARED_L2_SHAPE_N / BLOCK_N / 2;
        constexpr uint32_t kNumSharedL1Clusters = SHARED_L1_SHAPE_N / BLOCK_N / 2;
        const uint32_t num_shared_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        // Decode: fill the final routed wave with shared L2 instead of parking the first wave on its L1.
        const bool shared_l2_tail = kHasShared && fd_counts != nullptr && BLOCK_M == 16 && num_tokens <= 32;
        const bool is_shared_l2_early = not shared_l2_tail && num_shared_m_blocks * kNumSharedL2Clusters <= kNumSMs / 2;
        const bool early_shared_weights = kHasShared and kNumRanks == 1 and
            fd_counts != nullptr and BLOCK_M == 16 and num_tokens <= 32 and
            ((kNumExpertsPerRank % 256 != 0) or num_tokens <= 16) and
            num_shared_m_blocks * kNumSharedL1Clusters <= (kNumSMs / 2 - drp_lane_n);
        if (early_shared_weights) {
            // Static, unique shared-L1 ownership avoids touching an old call's
            // global counters before the predecessor/alias lifetime join.
            const uint32_t cluster = blockIdx.x / 2;
            static_assert(kNumSharedL1Clusters <= kNumSMs / 2,
                          "early shared L1 must fit one resident cluster wave");
            if (cluster < num_shared_m_blocks * kNumSharedL1Clusters) {
                const uint32_t m_block_idx = cluster / kNumSharedL1Clusters;
                const uint32_t n_cluster_idx = cluster % kNumSharedL1Clusters;
                const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
                task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
                publish_task(task_info_t(BlockPhase::SharedLinear1, 0, m_block_idx, n_cluster_idx,
                    m_block_idx, valid_m, uint32_t(SHARED_L1_SHAPE_N), uint32_t(SHARED_L1_SHAPE_K)), lane_idx);
            }
            // No input-dependent metadata or global workspace was read above.
            dependency_wait();  // dsv41 R1
        }
        if (fd_counts != nullptr) {
            // Fast dispatch: the routed counts are already known, so the first wave can be spread fairly
            fetch_expert_recv_count(false, true);
            const uint32_t n_m = num_shared_m_blocks;
            fair_s1 = kHasShared and not early_shared_weights ? n_m * kNumSharedL1Clusters : 0u;
            fair_s2 = (kHasShared and is_shared_l2_early) ? n_m * kNumSharedL2Clusters : 0u;
            fair_on = true;
        }
        if constexpr (kHasShared) {
            // Shared expert L1 tasks do not depend on dispatch; when host lane is active,
            // keep host-lane clusters focused on cold C2C tasks starting at t = 0.
            const bool skip_early_shared_on_lane = drp_h1 != 0 and drp_is_lane;
            if (not early_shared_weights and not skip_early_shared_on_lane)
                shared_mainloop<BlockPhase::SharedLinear1, SHARED_L1_SHAPE_N, SHARED_L1_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l1_task_count_ptr());
            if (is_shared_l2_early and not skip_early_shared_on_lane)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Wait dispatch's results when fast dispatch is off (fast dispatch already fetched and configured host lane above).
        if (fd_counts == nullptr)
            fetch_expert_recv_count(false, true);

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            fair_gate();
            task_info = get_next_task();
            if (task_info.is_valid()) {
                publish_task(task_info, lane_idx);
                ++ fair_published;
            }
        } while (task_info.is_valid());

        if constexpr (kHasShared) {
            if (not is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel.
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
    }
};

#endif

} // namespace deep_gemm::sched::tiered
