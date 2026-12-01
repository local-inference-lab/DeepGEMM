import os
import sys
import time
import types
import ctypes
import numpy as np
import torch
import torch.nn.functional as F

import deep_gemm
from deep_gemm.utils import align, per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.testing import calc_diff


class SingleRankGroup:
    def rank(self) -> int:
        return 0

    def size(self) -> int:
        return 1

    def barrier(self) -> None:
        pass


_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_mxfp4_expert(w_packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize one MXFP4 expert weight [N, K//2] u8 + [N, K//32] ue8m0 u8 -> [N, K] bf16."""
    lut = _FP4_LUT.to(w_packed_u8.device)
    lo = lut[(w_packed_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_packed_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_packed_u8.shape[0], -1)  # [N, K]
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)  # [N, K//32]
    vals = (vals.view(w_packed_u8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape(w_packed_u8.shape[0], -1)
    return vals.to(torch.bfloat16)


def pack_ue8m0_for_megamoe(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert raw [E, N, K//32] u8 UE8M0 scales to MN-major packed int32 UE8M0 layout for MegaMoE."""
    # DeepGEMM expects [E, N, K//128] int32 with strides (N*packed_k, 1, N) (MN-major per expert),
    # then UTCCP-transposed via transform_weights_for_mega_moe.
    e, n, k32 = scale_u8.shape
    assert k32 % 4 == 0
    packed = scale_u8.contiguous().view(torch.int32)  # [E, N, K//128] K-major
    out = torch.empty_strided((e, n, k32 // 4), (n * (k32 // 4), 1, n), dtype=torch.int32, device=scale_u8.device)
    out.copy_(packed)
    return out


def pack_1bit_csf_native(scale_u8_cpu: np.ndarray):
    """Pack raw [E, N, K//32] uint8 UE8M0 scales into 16B-aligned per-N-tile 1-bit CSF packets + overflow."""
    e, n, k32 = scale_u8_cpu.shape
    assert n % 128 == 0 and k32 % 4 == 0
    k_tiles = k32 // 4
    assert k_tiles <= 64
    n_tiles = n // 128
    total_ntiles = e * n_tiles

    # Pick optimal per-row base b maximizing coverage of {b, b+1}.
    sub = scale_u8_cpu.astype(np.int16)
    min_v = int(sub.min())
    max_v = int(sub.max())
    best_cov = np.full((e, n), -1, dtype=np.int32)
    best_base = np.zeros((e, n), dtype=np.uint8)
    for b in range(min_v, max_v + 1):
        cov = ((sub == b) | (sub == b + 1)).sum(axis=-1)
        better = cov > best_cov
        best_cov = np.where(better, cov, best_cov)
        best_base = np.where(better, np.uint8(b), best_base)

    diff = sub - best_base[:, :, None].astype(np.int16)
    sel_bit = (diff == 1).astype(np.uint8)
    is_exc = (diff != 0) & (diff != 1)

    # Pack 1-bit selectors into [total_ntiles, k_tiles, 32] uint16 (lane l gets 4 nibbles for rows l+{0,32,64,96}).
    # Within each k_block (4 cols), bit c (0..3) corresponds to col kb*4 + c.
    sel_kb = sel_bit.reshape(total_ntiles, 4, 32, k_tiles, 4).astype(np.uint16)
    nibs = (
        sel_kb[..., 0]
        | (sel_kb[..., 1] << np.uint16(1))
        | (sel_kb[..., 2] << np.uint16(2))
        | (sel_kb[..., 3] << np.uint16(3))
    )  # [total_ntiles, 4, 32, k_tiles]
    bits16 = (
        nibs[:, 0]
        | (nibs[:, 1] << np.uint16(4))
        | (nibs[:, 2] << np.uint16(8))
        | (nibs[:, 3] << np.uint16(12))
    )  # [total_ntiles, 32, k_tiles]

    hdr_off = 128 + k_tiles * 64
    inline_cap = 64
    pkt_bytes = hdr_off + 16 + inline_cap * 4
    pkts = np.zeros((total_ntiles, pkt_bytes), dtype=np.uint8)
    pkts[:, :128] = best_base.reshape(total_ntiles, 4, 32).transpose(0, 2, 1).reshape(total_ntiles, 128)
    pkts[:, 128:hdr_off] = np.ascontiguousarray(bits16.transpose(0, 2, 1)).view(np.uint8).reshape(total_ntiles, k_tiles * 64)

    # Collect exceptions.
    exc_e, exc_row, exc_col = np.nonzero(is_exc)
    if exc_e.size == 0:
        return pkts, np.zeros(4, dtype=np.uint32)

    all_nt = exc_e * n_tiles + (exc_row // 128)
    all_kb = exc_col // 4
    local = ((exc_row & 31) << 4) | (((exc_row & 127) >> 5) << 2) | (exc_col & 3)
    vals = scale_u8_cpu[exc_e, exc_row, exc_col].astype(np.uint32)
    all_rec = (all_kb.astype(np.uint32) << np.uint32(24)) | (vals << np.uint32(16)) | local.astype(np.uint32)

    sort_key = all_nt * k_tiles + all_kb
    order = np.argsort(sort_key, kind="stable")
    all_nt = all_nt[order]
    all_rec = all_rec[order]
    sort_key = sort_key[order]

    nt_counts = np.bincount(all_nt, minlength=total_ntiles)
    nt_starts = np.empty(total_ntiles + 1, dtype=np.int64)
    nt_starts[0] = 0
    np.cumsum(nt_counts, out=nt_starts[1:])

    tile_kb_counts = np.bincount(sort_key, minlength=total_ntiles * k_tiles)
    nz = (tile_kb_counts.reshape(total_ntiles, k_tiles) > 0).astype(np.uint64)
    exc_mask = (nz << np.arange(k_tiles, dtype=np.uint64)).sum(axis=-1, dtype=np.uint64)

    ovf_chunks = []
    ovf_cursor = 0
    ovf_offs = np.zeros(total_ntiles, dtype=np.uint32)
    inline_view = pkts[:, hdr_off + 16:pkt_bytes].view(np.uint32)
    for nt in np.flatnonzero(nt_counts):
        s = int(nt_starts[nt])
        c = int(nt_counts[nt])
        n_in = min(c, inline_cap)
        inline_view[nt, :n_in] = all_rec[s:s + n_in]
        if c > inline_cap:
            ovf_offs[nt] = ovf_cursor
            rem = all_rec[s + inline_cap:s + c]
            pad = (-rem.size) & 3
            if pad:
                rem = np.pad(rem, (0, pad), mode="constant")
            ovf_chunks.append(rem)
            ovf_cursor += int(rem.size)

    hdr_view = pkts[:, hdr_off:hdr_off + 16].view(np.uint32)
    hdr_view[:, 0] = (exc_mask & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hdr_view[:, 1] = (exc_mask >> np.uint64(32)).astype(np.uint32)
    hdr_view[:, 2] = nt_counts.astype(np.uint32)
    hdr_view[:, 3] = ovf_offs

    overflow = np.ascontiguousarray(np.concatenate(ovf_chunks), dtype=np.uint32) if ovf_chunks else np.zeros(4, dtype=np.uint32)
    return pkts, overflow


def ergo_moe_reference(
    x_bf16: torch.Tensor,
    up_u8: torch.Tensor,
    up_sf_u8: torch.Tensor,
    down_u8: torch.Tensor,
    down_sf_u8: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact Ergo routed MoE reference: bf16(relu(x @ up^T)^2) @ down^T -> bf16(rms_norm(y, scale)) -> fp32 weighted sum."""
    num_tokens, hidden = x_bf16.shape
    num_topk = topk_idx.shape[1]
    out = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x_bf16.device)
    touched = torch.unique(topk_idx[topk_idx >= 0]).tolist()
    deq_up = {e: dequant_mxfp4_expert(up_u8[e].cuda(), up_sf_u8[e].cuda()) for e in touched}
    deq_down = {e: dequant_mxfp4_expert(down_u8[e].cuda(), down_sf_u8[e].cuda()) for e in touched}
    for slot in range(num_topk):
        for e in torch.unique(topk_idx[:, slot]).tolist():
            if e < 0:
                continue
            rows = (topk_idx[:, slot] == e).nonzero(as_tuple=True)[0]
            h = F.linear(x_bf16[rows], deq_up[e]).float()
            h = torch.square(F.relu(h)).to(torch.bfloat16)
            y = F.linear(h, deq_down[e])
            y_norm = F.rms_norm(y.float(), (hidden,), expert_norm_scale[e], eps).to(torch.bfloat16).float()
            out[rows] += topk_weights[rows, slot, None] * y_norm
    return out.to(torch.bfloat16)


def test_real_ergo_layer2():
    from safetensors import safe_open

    shard = "/data/checkpoints/Ergo/model-00004-of-00065.safetensors"
    print(f"\n=== Loading real Ergo layers.2 MXFP4 weights from {shard} ===")
    with safe_open(shard, framework="pt", device="cpu") as f:
        up_u8 = f.get_tensor("layers.2.feed_forward.up_proj")               # [256, 4096, 4096] u8
        up_sf_u8 = f.get_tensor("layers.2.feed_forward.up_proj_scale")      # [256, 4096, 256] u8
        down_u8 = f.get_tensor("layers.2.feed_forward.down_proj")           # [256, 8192, 2048] u8
        down_sf_u8 = f.get_tensor("layers.2.feed_forward.down_proj_scale")  # [256, 8192, 128] u8
        exp_norm = f.get_tensor("layers.2.feed_forward.expert_output_norm.scale").cuda().contiguous()

    num_experts, inter, half_h = up_u8.shape
    hidden = half_h * 2
    num_topk = 8
    max_tokens = 1920
    group = SingleRankGroup()

    print(f"Geometry: E={num_experts}, H={hidden}, I={inter}, K={num_topk}")
    l1_w_gpu = up_u8.view(torch.int8).cuda().contiguous()
    l2_w_gpu = down_u8.view(torch.int8).cuda().contiguous()
    l1_sf_gpu = pack_ue8m0_for_megamoe(up_sf_u8.cuda())
    l2_sf_gpu = pack_ue8m0_for_megamoe(down_sf_u8.cuda())
    (l1_w_t, l1_sf_t), (l2_w_t, l2_sf_t) = deep_gemm.transform_weights_for_mega_moe(
        (l1_w_gpu, l1_sf_gpu), (l2_w_gpu, l2_sf_gpu), activation="relu2"
    )

    sym_buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, max_tokens, num_topk, hidden, inter,
        num_shared_experts=0, mma_type="fp8xfp4", activation="relu2", with_post_norm=True
    )

    torch.manual_seed(42)

    def run_and_check(num_tokens: int, *, label: str, l1_pair, l2_pair, control=None, host_rows=0, hbm_slots=-1):
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda")
        topk_w, topk_i = torch.topk(torch.sigmoid(scores), num_topk, dim=-1, largest=True, sorted=False)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * (2.0 * (2.0 ** 0.5))

        x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        sym_buf.x[:num_tokens].copy_(x_fp8)
        sym_buf.x_sf[:num_tokens].copy_(x_sf)
        sym_buf.topk_idx[:num_tokens].copy_(topk_i)
        sym_buf.topk_weights[:num_tokens].copy_(topk_w)

        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        deep_gemm.fp8_fp4_mega_moe_tiered(
            y, l1_pair, l2_pair, sym_buf,
            control=control, host_rows=host_rows, hbm_slots=hbm_slots,
            activation="relu2", fast_math=True,
            post_expert_norm_weight=exp_norm, post_norm_eps=1e-12,
        )
        torch.cuda.synchronize()

        ref = ergo_moe_reference(x, up_u8, up_sf_u8, down_u8, down_sf_u8, exp_norm, topk_i, topk_w, eps=1e-12)
        diff = calc_diff(y, ref)
        max_err = (y.float() - ref.float()).abs().max().item()
        print(f"  [{label}] T={num_tokens:4d}: calc_diff={diff:.6f}, max_abs={max_err:.4f}")
        assert diff < 0.005, f"FAIL {label} T={num_tokens}: diff={diff}"
        return y

    print("\n--- 1. All-HBM native UE8M0 scales (mixed back-to-back T sequence) ---")
    for t in [512, 8, 128, 1, 16, 32, 64, 1024, 3]:
        run_and_check(t, label="HBM-native", l1_pair=(l1_w_t, l1_sf_t), l2_pair=(l2_w_t, l2_sf_t))

    print("\n--- 2. Packing real layers.2 1-bit MXFP4-CSF scales ---")
    t0 = time.time()
    l1_pkts_np, l1_ovf_np = pack_1bit_csf_native(up_sf_u8.numpy())
    l2_pkts_np, l2_ovf_np = pack_1bit_csf_native(down_sf_u8.numpy())
    print(f"  Packed in {time.time()-t0:.2f}s: L1_pkts={l1_pkts_np.nbytes/1e6:.1f} MB, L1_ovf={l1_ovf_np.nbytes/1e6:.1f} MB, "
          f"L2_pkts={l2_pkts_np.nbytes/1e6:.1f} MB, L2_ovf={l2_ovf_np.nbytes/1e6:.1f} MB")

    l1_pkts = torch.from_numpy(l1_pkts_np).cuda()
    l1_ovf = torch.from_numpy(l1_ovf_np.view(np.int32)).cuda()
    l2_pkts = torch.from_numpy(l2_pkts_np).cuda()
    l2_ovf = torch.from_numpy(l2_ovf_np.view(np.int32)).cuda()
    csf_desc = torch.tensor(
        [l1_pkts.data_ptr(), l1_ovf.data_ptr(), l2_pkts.data_ptr(), l2_ovf.data_ptr(), 0, 0, 0, 0],
        dtype=torch.int64, device="cuda"
    )
    empty_sf = torch.empty((0,), dtype=torch.int32, device="cuda")

    # DRCH (all-HBM + inline 1-bit CSF)
    ctl_drch = torch.zeros(16 + num_experts, dtype=torch.int32, device="cuda")
    ctl_drch[0] = 0x48435244  # "DRCH"
    ctl_drch[:16].view(torch.int64)[2] = csf_desc.data_ptr()
    for t in [8, 128, 1, 64]:
        run_and_check(t, label="DRCH-CSF", l1_pair=(l1_w_t, empty_sf), l2_pair=(l2_w_t, empty_sf), control=ctl_drch)

    print("\n--- 3. Dynamic tiered HBM (75 slots) + Grace pinned host (181 cold) + inline 1-bit CSF (DRIC) ---")
    hbm_slots = 75
    host_l1 = up_u8.view(torch.int8).pin_memory()
    host_l2 = down_u8.view(torch.int8).pin_memory()
    hbm_l1 = l1_w_t[:hbm_slots].contiguous()
    hbm_l2 = l2_w_t[:hbm_slots].contiguous()
    layer_epoch = torch.zeros(1, dtype=torch.int32, device="cuda")

    ctl_dric = torch.zeros(16 + num_experts, dtype=torch.int32, device="cuda")
    ctl_dric[0] = 0x43495244  # "DRIC"
    ctl_dric[1] = num_experts - hbm_slots
    ctl_dric[10] = 4  # host_lane_clusters
    # Host base addresses at control + 2 (int32 offset 2 => uint64 indices [0..3] starting at word 2):
    # Wait: control words 2..3 = host_l1, words 4..5 = csf_desc (uint64[2] of control!), words 6..7 = host_l2!
    ctl_u64 = ctl_dric[:16].view(torch.int64)
    ctl_u64[1] = host_l1.data_ptr()      # words 2..3 -> drp_desc+0 base
    ctl_u64[2] = csf_desc.data_ptr()     # words 4..5 -> csf_desc
    ctl_u64[3] = host_l2.data_ptr()      # words 6..7 -> drp_desc+2 base
    ctl_u64[6] = layer_epoch.data_ptr()  # words 12..13 -> epoch RCU
    # Map experts 0..74 -> HBM slot 0..74, experts 75..255 -> -1 (Grace C2C host row)
    slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    slot_map[:hbm_slots] = torch.arange(hbm_slots, dtype=torch.int32, device="cuda")
    ctl_dric[16:].copy_(slot_map)

    for t in [1, 8, 64, 128, 512]:
        run_and_check(
            t, label="DRIC-75HBM-181Grace-CSF",
            l1_pair=(hbm_l1, empty_sf), l2_pair=(hbm_l2, empty_sf),
            control=ctl_dric, host_rows=num_experts, hbm_slots=hbm_slots,
        )

    print("\n--- 4. Quick GB300 Latency Snapshot (Ergo layers.2, 256E/top-8, H=8192, I=4096) ---")
    for label, l1p, l2p, ctl, hr, hs in [
        ("HBM-only + CSF (DRCH)", (l1_w_t, empty_sf), (l2_w_t, empty_sf), ctl_drch, 0, -1),
        ("75-HBM / 181-Grace + CSF (DRIC)", (hbm_l1, empty_sf), (hbm_l2, empty_sf), ctl_dric, num_experts, hbm_slots),
    ]:
        for t in [1, 8, 64, 512]:
            x = torch.randn((t, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
            scores = torch.randn((t, num_experts), dtype=torch.float32, device="cuda")
            topk_w, topk_i = torch.topk(torch.sigmoid(scores), num_topk, dim=-1, largest=True, sorted=False)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * (2.0 * (2.0 ** 0.5))
            x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            sym_buf.x[:t].copy_(x_fp8)
            sym_buf.x_sf[:t].copy_(x_sf)
            sym_buf.topk_idx[:t].copy_(topk_i)
            sym_buf.topk_weights[:t].copy_(topk_w)
            y = torch.empty((t, hidden), dtype=torch.bfloat16, device="cuda")
            for _ in range(3):
                deep_gemm.fp8_fp4_mega_moe_tiered(
                    y, l1p, l2p, sym_buf, control=ctl, host_rows=hr, hbm_slots=hs,
                    activation="relu2", fast_math=True, post_expert_norm_weight=exp_norm, post_norm_eps=1e-12,
                )
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 10
            s_ev.record()
            for _ in range(iters):
                deep_gemm.fp8_fp4_mega_moe_tiered(
                    y, l1p, l2p, sym_buf, control=ctl, host_rows=hr, hbm_slots=hs,
                    activation="relu2", fast_math=True, post_expert_norm_weight=exp_norm, post_norm_eps=1e-12,
                )
            e_ev.record()
            torch.cuda.synchronize()
            ms = s_ev.elapsed_time(e_ev) / iters
            print(f"  {label:34s} T={t:4d}: {ms:6.3f} ms/layer  (63L ~ {ms*63:6.1f} ms)")


def test_swiglu_regression():
    print("\n=== SwiGLU Regression Check ===")
    group = SingleRankGroup()
    num_experts, hidden, inter, num_topk = 32, 4096, 2048, 4
    max_tokens = 1920
    sym_buf = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, max_tokens, num_topk, hidden, inter,
        num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu",
    )
    torch.manual_seed(7)
    w1_bf16 = torch.randn((num_experts, inter * 2, hidden), dtype=torch.bfloat16, device="cuda") * 0.2
    w2_bf16 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device="cuda") * 0.2

    def cast_fp4(w):
        g, n, k = w.shape
        out_w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
        out_sf_f = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float)
        for i in range(g):
            out_w[i], out_sf_f[i] = per_token_cast_to_fp4(w[i], use_ue8m0=True, gran_k=32)
        out_sf_u8 = (out_sf_f.view(torch.int32) >> 23).to(torch.uint8)
        out_sf = deep_gemm.transform_sf_into_required_layout(out_sf_f, n, k, (1, 32), g)
        return (out_w, out_sf), (out_w.view(torch.uint8), out_sf_u8)

    l1_raw, l1_deq_src = cast_fp4(w1_bf16)
    l2_raw, l2_deq_src = cast_fp4(w2_bf16)
    l1_t, l2_t = deep_gemm.transform_weights_for_mega_moe(l1_raw, l2_raw, activation="swiglu")
    w1_deq = torch.stack([dequant_mxfp4_expert(l1_deq_src[0][e], l1_deq_src[1][e]) for e in range(num_experts)])
    w2_deq = torch.stack([dequant_mxfp4_expert(l2_deq_src[0][e], l2_deq_src[1][e]) for e in range(num_experts)])
    for t in [8, 128]:
        x = torch.randn((t, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
        scores = torch.randn((t, num_experts), dtype=torch.float32, device="cuda")
        topk_w, topk_i = torch.topk(torch.softmax(scores, dim=-1), num_topk, dim=-1)
        x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        sym_buf.x[:t].copy_(x_fp8)
        sym_buf.x_sf[:t].copy_(x_sf)
        sym_buf.topk_idx[:t].copy_(topk_i)
        sym_buf.topk_weights[:t].copy_(topk_w)
        y = torch.empty((t, hidden), dtype=torch.bfloat16, device="cuda")
        deep_gemm.fp8_fp4_mega_moe_tiered(y, l1_t, l2_t, sym_buf, activation="swiglu", fast_math=True)
        torch.cuda.synchronize()
        # SwiGLU ref on dequantized FP4 weights
        ref = torch.zeros((t, hidden), dtype=torch.float32, device="cuda")
        for slot in range(num_topk):
            for e in torch.unique(topk_i[:, slot]).tolist():
                rows = (topk_i[:, slot] == e).nonzero(as_tuple=True)[0]
                gu = F.linear(x[rows], w1_deq[e]).float()
                g_part, u_part = gu[:, :inter], gu[:, inter:]
                h = (F.silu(g_part) * u_part * topk_w[rows, slot, None]).to(torch.bfloat16)
                ref[rows] += F.linear(h, w2_deq[e]).float()
        diff = calc_diff(y, ref.to(torch.bfloat16))
        print(f"  [SwiGLU-regression] T={t:4d}: calc_diff={diff:.6f}")
        assert diff < 0.005, f"SwiGLU regression FAIL T={t}: diff={diff}"


if __name__ == "__main__":
    test_swiglu_regression()
    test_real_ergo_layer2()
    print("\nALL TESTS PASSED!")
