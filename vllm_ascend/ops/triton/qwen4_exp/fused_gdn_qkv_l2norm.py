# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused persistent Triton-Ascend kernel for GDN prefill Q/K/V layout + L2-norm.

Replaces the 5-kernel preprocessing sequence in ``_chunk_gated_delta_rule_fused``
(``q.contiguous()``, ``l2norm_fwd(q)``, ``k.contiguous()``, ``l2norm_fwd(k)``,
``v.contiguous()``) with a single persistent Triton pass reading arbitrary
strided ``[1, T, H, D]`` views (including head-first ``causal_conv1d_fn`` outputs
and mixed-batch prefill slices) and writing contiguous TND ``[T, H, D]`` outputs.
"""

from __future__ import annotations

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_GDN_FUSED_QKV_NORM_BT = 64
_GDN_FUSED_QKV_NORM_MAX_D = 256
_GDN_FUSED_QKV_NORM_LOGGED = False


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def can_use_fused_gdn_prefill_qkv_l2norm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    if (
        q.device.type != "npu"
        or k.device != q.device
        or v.device != q.device
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        return False
    t, nk, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    if t <= 0 or nk <= 0 or d <= 0 or d > _GDN_FUSED_QKV_NORM_MAX_D or not _is_power_of_two(d):
        return False
    if k.shape != (1, t, nk, d) or v.shape[1] != t or v.shape[3] != d or v.shape[2] <= 0:
        return False
    return q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1


@triton.jit(do_not_specialize=["T", "sq_t", "sq_h", "sk_t", "sk_h", "sv_t", "sv_h"])
def _fused_gdn_prefill_qkv_l2norm_kernel(
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    sq_t,
    sq_h,
    sk_t,
    sk_h,
    sv_t,
    sv_h,
    NK: tl.constexpr,
    NV: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    n_t = (T + BT - 1) // BT
    total_h = 2 * NK + NV
    total_tasks = n_t * total_h
    t_per = (total_tasks + NUM_PROGS - 1) // NUM_PROGS
    start = pid * t_per
    end = tl.minimum(start + t_per, total_tasks)
    t_off = tl.arange(0, BT)[:, None]
    d_off = tl.arange(0, D)[None, :]
    task = start
    while task < end:
        tb = task // total_h
        h = task % total_h
        t_idx = (tb * BT + t_off).to(tl.int64)
        mask = t_idx < T
        if h < NK:
            src = tl.load(q_in_ptr + t_idx * sq_t + h * sq_h + d_off, mask=mask, other=0.0)
            x = src.to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + EPS)
            out = (x * inv).to(q_out_ptr.dtype.element_ty)
            tl.store(q_out_ptr + (t_idx * NK + h) * D + d_off, out, mask=mask)
        elif h < 2 * NK:
            kh = h - NK
            src = tl.load(k_in_ptr + t_idx * sk_t + kh * sk_h + d_off, mask=mask, other=0.0)
            x = src.to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + EPS)
            out = (x * inv).to(k_out_ptr.dtype.element_ty)
            tl.store(k_out_ptr + (t_idx * NK + kh) * D + d_off, out, mask=mask)
        else:
            vh = h - 2 * NK
            src = tl.load(v_in_ptr + t_idx * sv_t + vh * sv_h + d_off, mask=mask, other=0.0)
            tl.store(v_out_ptr + (t_idx * NV + vh) * D + d_off, src, mask=mask)
        task += 1


def fused_gdn_prefill_qkv_l2norm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global _GDN_FUSED_QKV_NORM_LOGGED
    t, nk, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    nv = int(v.shape[2])
    q_out = torch.empty((t, nk, d), dtype=q.dtype, device=q.device)
    k_out = torch.empty((t, nk, d), dtype=k.dtype, device=k.device)
    v_out = torch.empty((t, nv, d), dtype=v.dtype, device=v.device)
    init_device_properties_triton()
    try:
        vcn = int(get_vectorcore_num())
    except AssertionError:
        vcn = 48
    bt = _GDN_FUSED_QKV_NORM_BT
    total_tasks = ((t + bt - 1) // bt) * (2 * nk + nv)
    npg = max(1, min(vcn, total_tasks))
    _fused_gdn_prefill_qkv_l2norm_kernel[(npg,)](
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        t,
        q.stride(1),
        q.stride(2),
        k.stride(1),
        k.stride(2),
        v.stride(1),
        v.stride(2),
        NK=nk,
        NV=nv,
        D=d,
        BT=bt,
        NUM_PROGS=npg,
        EPS=float(eps),
    )
    if not _GDN_FUSED_QKV_NORM_LOGGED:
        _GDN_FUSED_QKV_NORM_LOGGED = True
        logger.info("[GDN-PREFILL-FUSED-QKV-NORM] Active T=%d Nk=%d Nv=%d D=%d progs=%d", t, nk, nv, d, npg)
    return q_out, k_out, v_out
