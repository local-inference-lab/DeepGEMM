#pragma once

#include <format>
#include <torch/python.h>

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe_tiered.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static void sm100_fp8_fp4_mega_moe_tiered(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l1_acts_sf,
    const torch::Tensor& shared_l2_acts, const torch::Tensor& shared_l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& shared_l1_weights_sf, const torch::Tensor& shared_l2_weights_sf,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const float& activation_alpha,
    const float& activation_beta,
    const bool& fast_math,
    const bool& shared_first = false,
    const int& num_sms_override = 0,
    const bool& is_gated = true,
    const std::optional<torch::Tensor>& post_expert_norm_weight = std::nullopt,
    const float& post_norm_eps = 1e-12f,
    const bool& tiled_weights = false,
    const bool& l1_only_sparse = false,
    const std::optional<torch::Tensor>& sparse_act_idx = std::nullopt,
    const std::optional<torch::Tensor>& sparse_act_cnt = std::nullopt,
    const std::optional<torch::Tensor>& sparse_act_val = std::nullopt,
    const std::optional<torch::Tensor>& sparse_block_meta = std::nullopt,
    const std::optional<torch::Tensor>& sparse_num_blocks = std::nullopt,
    const std::optional<torch::Tensor>& sparse_tile_done = std::nullopt,
    const std::optional<torch::Tensor>& sparse_ready_chunks = std::nullopt,
    const std::optional<torch::Tensor>& sparse_ready_chunk_tail = std::nullopt,
    const std::optional<torch::Tensor>& sparse_published_blocks = std::nullopt
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const int l1_shape_n = is_gated ? intermediate_hidden * 2 : intermediate_hidden;
    const int shared_l1_shape_n = is_gated ? shared_intermediate_hidden * 2 : shared_intermediate_hidden;

    const bool use_csf_scales = (l1_weights_sf.numel() == 0 and l2_weights_sf.numel() == 0);
    const bool with_post_norm = post_expert_norm_weight.has_value();

    // Heuristics
    const auto config = tiered::get_tiered_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4, use_csf_scales, is_gated);

    // Make tensormap
    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    const int l1_out_block_n = is_gated ? (config.block_n / 2) : config.block_n;
    const int l1_out_swizzle = is_gated ? (config.swizzle_acts_mode / 2) : config.swizzle_acts_mode;
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_sf_ring_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1)));
    const auto tensor_map_l1_weights = tiled_weights
        ? make_tma_2d_desc(l1_weights,
                           config.block_k,
                           num_experts_per_rank * (l1_shape_n / config.load_block_n) * (hidden / config.block_k) * config.load_block_n,
                           config.block_k, config.load_block_n,
                           config.block_k / 2,
                           config.swizzle_weights_mode)
        : make_tma_2d_desc(l1_weights,
                           hidden, num_experts_per_rank * l1_shape_n,
                           config.block_k, config.load_block_n,
                           static_cast<int>(l1_weights.stride(-2)),
                           config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = use_csf_scales ? tensor_map_l1_acts_sf : make_tma_sf_desc(
                                                           cute::UMMA::Major::MN, l1_weights_sf,
                                                           l1_shape_n, hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    // NOTES: L1 output and L2 activations are the same tensor.
    // Gated SwiGLU halves N width (`BLOCK_N / 2`, 64B swizzle); non-gated ReLU2 keeps full `BLOCK_N` (128B swizzle).
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden, config.num_ring_tokens,
                                                       l1_out_block_n, config.store_block_m,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       l1_out_swizzle);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_sf_ring_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = l1_only_sparse ? tensor_map_l1_weights : (tiled_weights
        ? make_tma_2d_desc(l2_weights,
                           config.block_k,
                           num_experts_per_rank * (hidden / config.load_block_n) * (intermediate_hidden / config.block_k) * config.load_block_n,
                           config.block_k, config.load_block_n,
                           config.block_k / 2,
                           config.swizzle_weights_mode)
        : make_tma_2d_desc(l2_weights,
                           intermediate_hidden, num_experts_per_rank * hidden,
                           config.block_k, config.load_block_n,
                           static_cast<int>(l2_weights.stride(-2)),
                           config.swizzle_weights_mode));
    const auto tensor_map_l2_weights_sf = (use_csf_scales or l1_only_sparse) ? tensor_map_l2_acts_sf : make_tma_sf_desc(
                                                           cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_weights,
        hidden, shared_l1_shape_n,
        config.block_k, config.load_block_n,
        static_cast<int>(shared_l1_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf,
        shared_l1_shape_n, hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        l1_out_block_n, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        l1_out_swizzle) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_weights,
        shared_intermediate_hidden, hidden,
        config.block_k, config.load_block_n,
        static_cast<int>(shared_l2_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    // Stats and optional per-expert post-norm weights
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    const float* post_expert_norm_weight_ptr = nullptr;
    if (post_expert_norm_weight.has_value())
        post_expert_norm_weight_ptr = post_expert_norm_weight->data_ptr<float>();
    uint16_t* sparse_act_idx_ptr = sparse_act_idx.has_value() ? reinterpret_cast<uint16_t*>(sparse_act_idx->data_ptr()) : nullptr;
    int32_t* sparse_act_cnt_ptr = sparse_act_cnt.has_value() ? sparse_act_cnt->data_ptr<int32_t>() : nullptr;
    void* sparse_act_val_ptr = sparse_act_val.has_value() ? sparse_act_val->data_ptr() : nullptr;
    int32_t* sparse_block_meta_ptr = sparse_block_meta.has_value() ? sparse_block_meta->data_ptr<int32_t>() : nullptr;
    int32_t* sparse_num_blocks_ptr = sparse_num_blocks.has_value() ? sparse_num_blocks->data_ptr<int32_t>() : nullptr;
    int32_t* sparse_tile_done_ptr = sparse_tile_done.has_value() ? sparse_tile_done->data_ptr<int32_t>() : nullptr;
    int32_t* sparse_ready_chunks_ptr = sparse_ready_chunks.has_value() ? sparse_ready_chunks->data_ptr<int32_t>() : nullptr;
    int32_t* sparse_ready_chunk_tail_ptr = sparse_ready_chunk_tail.has_value() ? sparse_ready_chunk_tail->data_ptr<int32_t>() : nullptr;
    int32_t* sparse_published_blocks_ptr = sparse_published_blocks.has_value() ? sparse_published_blocks->data_ptr<int32_t>() : nullptr;

    const int max_device_sms = jit->device.get_num_sms();
    DG_HOST_ASSERT(num_sms_override == 0 or (0 < num_sms_override and num_sms_override <= max_device_sms));
    const auto num_sms = num_sms_override > 0 ? num_sms_override : runtime->get_num_sms();

    // Compile
    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe_tiered", std::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_tiered.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_tiered_impl<
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {},
        {}
    >);
}};
)", num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        to_string(activation_alpha),
        to_string(activation_beta),
        fast_math ? "true" : "false",
        to_string(l1_weights.scalar_type()) + ", " + (shared_first ? "true" : "false") + ", " +
            (use_csf_scales ? "true" : "false") + ", " + (is_gated ? "true" : "false") + ", " +
            (with_post_norm ? "true" : "false") + ", " + (tiled_weights ? "true" : "false") + ", " +
            (l1_only_sparse ? "true" : "false")));

    // Launch
    jit->launch(
        kernel, {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
            .enable_pdl = runtime->get_pdl() or (sparse_ready_chunks_ptr != nullptr),
        },
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        num_tokens,
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        tensor_map_l1_acts,
        tensor_map_l1_acts_sf,
        tensor_map_l1_weights,
        tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts,
        tensor_map_l2_acts_sf,
        tensor_map_l2_weights,
        tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts,
        tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights,
        tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts,
        tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights,
        tensor_map_shared_l2_weights_sf,
        post_expert_norm_weight_ptr,
        post_norm_eps,
        sparse_act_idx_ptr,
        sparse_act_cnt_ptr,
        sparse_act_val_ptr,
        sparse_block_meta_ptr,
        sparse_num_blocks_ptr,
        sparse_tile_done_ptr,
        sparse_ready_chunks_ptr,
        sparse_ready_chunk_tail_ptr,
        sparse_published_blocks_ptr);
}

} // namespace deep_gemm
