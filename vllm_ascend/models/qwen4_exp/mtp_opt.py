# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in speculative decoding (MTP) helpers for Qwen4-35B-A3B on Ascend.

Consolidates five default-OFF optimizations behind ``opt_config``:
  1. MTP hidden-buffer copy outside ``torch.compile`` (``VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE``)
  2. Lossless draft-only W8A8 FRACTAL_NZ ``lm_head`` (``VLLM_ASCEND_MTP_W8A8_LM_HEAD``)
  3. Lossless draft-only W8A8 FRACTAL_NZ routed MoE (``VLLM_ASCEND_MTP_W8A8_MOE``)
  4. Pure ``kv_producer`` MTP attention-only early exit & dead MLP pruning
     (``VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY`` + ``VLLM_ASCEND_PREFILL_MTP_KV_ONLY``)
  5. Domain-calibrated truncated draft vocab W8A8 FRACTAL_NZ local argmax
     (``VLLM_ASCEND_MTP_TRUNC_VOCAB_MAP``)

Target model weights and verification remain 100% untouched BF16.
"""

from __future__ import annotations

from collections.abc import Mapping
import gc
import json
import logging
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - allows zero-NPU stdlib UTs without torch
    torch = None  # type: ignore[assignment]

from vllm_ascend.models.qwen4_exp.opt_config import (
    mtp_trunc_vocab_map,
    mtp_w8a8_lm_head,
    mtp_w8a8_moe,
    prefill_mtp_allow_non_producer,
    prefill_mtp_attn_only,
    prefill_mtp_kv_only,
)

logger = logging.getLogger(__name__)

_O27E_LOGGED = False
_O30A_HIT_LOGGED = False
_O30B_HIT_LOGGED = False
_O31_HIT_LOGGED = False
_O34_HIT_LOGGED = False
_CUSTOM_OPS_REGISTERED = False


def check_prefill_mtp_role_allowed(
    kv_transfer_config: Any,
    *,
    allow_non_producer: bool = False,
) -> tuple[bool, str]:
    """Validate whether MTP attention-only pruning is permitted for this KV role.

    Strictly allowed only for pure ``kv_producer`` (Prefill-only) or standalone
    configs without ``kv_transfer_config``. Hard-refuses ``kv_consumer`` and
    ``kv_both`` unless ``allow_non_producer=True`` is explicitly requested.
    """
    if kv_transfer_config is None:
        return True, "no_kv_transfer_config"
    is_producer = bool(getattr(kv_transfer_config, "is_kv_producer", False))
    is_consumer = bool(getattr(kv_transfer_config, "is_kv_consumer", False))
    if is_producer and not is_consumer:
        return True, "pure_kv_producer"
    role = getattr(kv_transfer_config, "kv_role", "unknown")
    if allow_non_producer:
        return True, f"override_allowed:{role}"
    return False, f"refused_non_pure_producer:{role}"


def is_prefill_mtp_attn_only_active(
    env: Mapping[str, str] | None = None,
    *,
    kv_transfer_config: Any = ...,
) -> bool:
    """Return True iff opt-in pure-Prefill MTP pruning is active and role-safe."""
    if not prefill_mtp_attn_only(env=env):
        return False
    allow_non_prod = prefill_mtp_allow_non_producer(env=env)
    resolved_kv_cfg = kv_transfer_config
    if resolved_kv_cfg is ...:
        resolved_kv_cfg = None
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
            resolved_kv_cfg = getattr(cfg, "kv_transfer_config", None)
        except Exception:
            resolved_kv_cfg = None
    allowed, reason = check_prefill_mtp_role_allowed(resolved_kv_cfg, allow_non_producer=allow_non_prod)
    if not allowed:
        logger.error(
            "[PREFILL-MTP-ATTN-ONLY] REFUSED (%s); pruning is strictly restricted to pure kv_producer nodes.",
            reason,
        )
    return allowed


def unpack_mtp_hidden_buffer(model: Any, out: Any, *, enabled: bool) -> Any:
    """Copy deferred MTP multi-hidden tensor into ``_mtp_hidden_buffer`` outside compile."""
    global _O27E_LOGGED
    if not enabled:
        if (
            isinstance(out, tuple)
            and getattr(model, "_mtp_hidden_buffer", None) is not None
            and not getattr(model, "aux_hidden_state_layers", None)
        ):
            raise RuntimeError(
                "Stale torch_compile_cache detected: Qwen4ExpModel returned a deferred MTP tuple "
                "while VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE is OFF. Clear VLLM_CACHE_ROOT."
            )
        return out
    buf = getattr(model, "_mtp_hidden_buffer", None)
    if buf is None or not isinstance(out, tuple):
        return out
    import torch

    if len(out) == 2 and isinstance(out[1], torch.Tensor):
        sample_h, multi_h = out
        buf[: multi_h.shape[0]].copy_(multi_h)
        if not _O27E_LOGGED:
            _O27E_LOGGED = True
            logger.info(
                "[MTP-BUF-OUTSIDE-COMPILE] Active shape=%s buf=%s",
                tuple(multi_h.shape),
                tuple(buf.shape),
            )
        return sample_h
    if len(out) == 3 and isinstance(out[2], torch.Tensor):
        sample_h, aux_h, multi_h = out
        buf[: multi_h.shape[0]].copy_(multi_h)
        if not _O27E_LOGGED:
            _O27E_LOGGED = True
            logger.info(
                "[MTP-BUF-OUTSIDE-COMPILE] Active (aux) shape=%s buf=%s",
                tuple(multi_h.shape),
                tuple(buf.shape),
            )
        return sample_h, aux_h
    return out


def ensure_mtp_custom_ops_registered() -> bool:
    """Lazily register opt-in MTP custom ops on PrivateUse1."""
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return True
    try:
        import torch
        import torch_npu
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return False

    def _lmhead_w8a8_nz_impl(
        hidden_states: torch.Tensor, w_i8_nz: torch.Tensor, scale_f32: torch.Tensor
    ) -> torch.Tensor:
        qx, xs = torch_npu.npu_dynamic_quant(hidden_states)
        return torch_npu.npu_quant_matmul(
            qx, w_i8_nz, scale_f32, pertoken_scale=xs, output_dtype=torch.bfloat16
        )

    def _lmhead_w8a8_nz_fake(
        hidden_states: torch.Tensor, w_i8_nz: torch.Tensor, scale_f32: torch.Tensor
    ) -> torch.Tensor:
        del w_i8_nz
        return hidden_states.new_empty((*hidden_states.shape[:-1], scale_f32.shape[0]), dtype=torch.bfloat16)

    def _trunc_top_tokens_impl(
        hidden_states: torch.Tensor,
        w_i8_nz: torch.Tensor,
        scale_f32: torch.Tensor,
        vocab_map: torch.Tensor,
    ) -> torch.Tensor:
        qx, xs = torch_npu.npu_dynamic_quant(hidden_states)
        logits = torch_npu.npu_quant_matmul(
            qx, w_i8_nz, scale_f32, pertoken_scale=xs, output_dtype=torch.bfloat16
        )
        local_idx = torch.argmax(logits, dim=-1)
        return vocab_map.index_select(0, local_idx)

    def _trunc_top_tokens_fake(
        hidden_states: torch.Tensor,
        w_i8_nz: torch.Tensor,
        scale_f32: torch.Tensor,
        vocab_map: torch.Tensor,
    ) -> torch.Tensor:
        del w_i8_nz, scale_f32
        return hidden_states.new_empty(hidden_states.shape[:-1], dtype=vocab_map.dtype)

    def _w8a8_gmm_impl(
        hidden_states: torch.Tensor,
        weight_i8_nz: torch.Tensor,
        scale_bf16: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> torch.Tensor:
        global _O30B_HIT_LOGGED
        if not _O30B_HIT_LOGGED and not torch.compiler.is_compiling():
            _O30B_HIT_LOGGED = True
            logger.info(
                "[MTP-MOE-W8A8-NZ] Active M=%d K=%d w_shape=%s",
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                tuple(weight_i8_nz.shape),
            )
        qx, xs = torch_npu.npu_dynamic_quant(hidden_states)
        return torch_npu.npu_grouped_matmul(
            x=[qx],
            weight=[weight_i8_nz],
            scale=[scale_bf16],
            per_token_scale=[xs],
            split_item=3,
            group_list_type=group_list_type,
            group_type=0,
            group_list=group_list,
            output_dtype=torch.bfloat16,
        )[0]

    def _w8a8_gmm_fake(
        hidden_states: torch.Tensor,
        weight_i8_nz: torch.Tensor,
        scale_bf16: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> torch.Tensor:
        del weight_i8_nz, group_list, group_list_type
        return hidden_states.new_empty((hidden_states.shape[0], scale_bf16.shape[-1]), dtype=torch.bfloat16)

    direct_register_custom_op(
        op_name="qwen4_mtp_lmhead_w8a8_nz",
        op_func=_lmhead_w8a8_nz_impl,
        fake_impl=_lmhead_w8a8_nz_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
    direct_register_custom_op(
        op_name="qwen4_mtp_trunc_top_tokens",
        op_func=_trunc_top_tokens_impl,
        fake_impl=_trunc_top_tokens_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
    direct_register_custom_op(
        op_name="qwen4_mtp_w8a8_gmm",
        op_func=_w8a8_gmm_impl,
        fake_impl=_w8a8_gmm_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
    _CUSTOM_OPS_REGISTERED = True
    return True


def _ensure_quant_lm_head(mtp_model: Any):
    if not mtp_w8a8_lm_head():
        return None
    if not ensure_mtp_custom_ops_registered():
        return None
    import torch
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    lm_head = getattr(mtp_model, "lm_head", None)
    lp = getattr(mtp_model, "logits_processor", None)
    if lm_head is None or lp is None:
        return None
    if getattr(lm_head, "bias", None) is not None or getattr(lm_head, "tp_size", 1) != 1:
        return None
    if getattr(lp, "scale", 1.0) != 1.0 or getattr(lp, "soft_cap", None) is not None:
        return None
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.bfloat16 or w.device.type != "npu":
        return None
    ptr = w.data_ptr()
    if getattr(mtp_model, "_mtp_w8a8_lmhead_ptr", None) == ptr:
        return mtp_model._mtp_w8a8_lmhead_nz, mtp_model._mtp_w8a8_lmhead_scale
    if torch.npu.is_current_stream_capturing():
        return None
    n, k = w.shape
    s_f32 = torch.empty(n, dtype=torch.float32, device=w.device)
    q_nk = torch.empty((n, k), dtype=torch.int8, device=w.device)
    for st in range(0, n, 32768):
        ed = min(st + 32768, n)
        wf = w[st:ed].float()
        sc = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
        s_f32[st:ed] = sc
        q_nk[st:ed] = torch.round(wf / sc.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    w_i8_kn = q_nk.t().contiguous()
    del q_nk
    torch_npu.npu.config.allow_internal_format = True
    w_i8_nz = torch_npu.npu_format_cast(w_i8_kn, ACL_FORMAT_FRACTAL_NZ)
    del w_i8_kn
    fmt = int(torch_npu.get_npu_format(w_i8_nz))
    if fmt in (0, 2):
        return None
    mtp_model._mtp_w8a8_lmhead_nz = w_i8_nz
    mtp_model._mtp_w8a8_lmhead_scale = s_f32
    mtp_model._mtp_w8a8_lmhead_ptr = ptr
    logger.info(
        "[MTP-LMHEAD-W8A8-NZ] Ready shape=%s fmt=%d org_vocab=%d",
        tuple(w.shape),
        fmt,
        lp.org_vocab_size,
    )
    return w_i8_nz, s_f32


def _ensure_trunc_lm_head(mtp_model: Any):
    map_path = mtp_trunc_vocab_map()
    if not map_path or not ensure_mtp_custom_ops_registered():
        return None
    import torch
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    lm_head = getattr(mtp_model, "lm_head", None)
    lp = getattr(mtp_model, "logits_processor", None)
    if lm_head is None or lp is None or getattr(lm_head, "tp_size", 1) != 1:
        return None
    if getattr(lm_head, "bias", None) is not None or getattr(lp, "scale", 1.0) != 1.0:
        return None
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.bfloat16 or w.device.type != "npu":
        return None
    ptr = w.data_ptr()
    if getattr(mtp_model, "_mtp_trunc_ptr", None) == ptr:
        return mtp_model._mtp_trunc_nz, mtp_model._mtp_trunc_scale, mtp_model._mtp_trunc_vmap
    if torch.npu.is_current_stream_capturing():
        return None
    meta = json.loads(Path(map_path).read_text(encoding="utf-8"))
    vmap_list = meta.get("vocab_map") or []
    if not vmap_list or (len(vmap_list) % 256 != 0) or max(vmap_list) >= w.shape[0]:
        logger.warning("[MTP-TRUNC-VOCAB] Invalid vocab map %s; disabling.", map_path)
        return None
    vmap = torch.tensor(vmap_list, dtype=torch.int64, device=w.device)
    w_sub = w.index_select(0, vmap).float()
    sc = (w_sub.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    q_nk = torch.round(w_sub / sc.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    w_i8_kn = q_nk.t().contiguous()
    del w_sub, q_nk
    torch_npu.npu.config.allow_internal_format = True
    w_i8_nz = torch_npu.npu_format_cast(w_i8_kn, ACL_FORMAT_FRACTAL_NZ)
    del w_i8_kn
    fmt = int(torch_npu.get_npu_format(w_i8_nz))
    if fmt in (0, 2):
        return None
    mtp_model._mtp_trunc_nz = w_i8_nz
    mtp_model._mtp_trunc_scale = sc.to(torch.float32)
    mtp_model._mtp_trunc_vmap = vmap
    mtp_model._mtp_trunc_ptr = ptr
    logger.info(
        "[MTP-TRUNC-VOCAB] Ready draft_v=%d/%d fmt=%d cov=%.2f%%",
        len(vmap_list),
        w.shape[0],
        fmt,
        float(meta.get("coverage_pct", 0.0)),
    )
    return mtp_model._mtp_trunc_nz, mtp_model._mtp_trunc_scale, mtp_model._mtp_trunc_vmap


def _quantize_mtp_routed_experts(mtp_model: Any) -> bool:
    if not mtp_w8a8_moe() or not ensure_mtp_custom_ops_registered():
        return False
    if getattr(mtp_model, "_mtp_w8a8_moe_done", False):
        return True
    import torch
    import torch_npu
    from torch.nn import Parameter
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ

    if torch.npu.is_current_stream_capturing():
        return False
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        if getattr(get_ascend_config().ascend_compilation_config, "enable_super_kernel", False):
            logger.warning(
                "[MTP-MOE-W8A8-NZ] enable_super_kernel=True is active; draft MoE W8A8 is recommended "
                "when enable_npugraph_ex=False so custom ops do not split SuperKernel."
            )
    except Exception:
        pass
    target_root = getattr(mtp_model, "model", mtp_model)
    hidden_size = int(getattr(target_root, "hidden_size", getattr(mtp_model, "hidden_size", 2048)))
    converted = 0
    for _mname, mod in target_root.named_modules():
        w13 = getattr(mod, "w13_weight", None)
        w2 = getattr(mod, "w2_weight", None)
        if not isinstance(w13, torch.Tensor) or not isinstance(w2, torch.Tensor):
            continue
        qm = getattr(mod, "quant_method", None)
        if not isinstance(qm, AscendUnquantizedFusedMoEMethod):
            continue
        if getattr(mod, "_mtp_w8a8_moe", False) or getattr(qm.moe, "has_bias", False):
            continue
        if w13.ndim != 3 or w2.ndim != 3 or w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            continue
        if w13.device.type != "npu" or w2.device.type != "npu":
            continue
        if w13.shape[1] != hidden_size or w2.shape[2] != hidden_size:
            continue
        w13_nd = torch_npu.npu_format_cast(w13.data, ACL_FORMAT_FRACTAL_ND).contiguous()
        w2_nd = torch_npu.npu_format_cast(w2.data, ACL_FORMAT_FRACTAL_ND).contiguous()
        bf16_bytes = w13_nd.nbytes + w2_nd.nbytes
        e, h, two_i = w13_nd.shape
        s13 = torch.empty((e, two_i), dtype=torch.bfloat16, device=w13.device)
        q13 = torch.empty((e, h, two_i), dtype=torch.int8, device=w13.device)
        for st in range(0, e, 32):
            ed = min(st + 32, e)
            wf = w13_nd[st:ed].float()
            sc = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            s13[st:ed] = sc.to(torch.bfloat16)
            q13[st:ed] = torch.round(wf / sc.unsqueeze(1)).clamp(-128, 127).to(torch.int8)
        del w13_nd
        s2 = torch.empty((e, w2_nd.shape[2]), dtype=torch.bfloat16, device=w2.device)
        q2 = torch.empty_like(w2_nd, dtype=torch.int8)
        for st in range(0, e, 32):
            ed = min(st + 32, e)
            wf = w2_nd[st:ed].float()
            sc = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            s2[st:ed] = sc.to(torch.bfloat16)
            q2[st:ed] = torch.round(wf / sc.unsqueeze(1)).clamp(-128, 127).to(torch.int8)
        del w2_nd
        torch_npu.npu.config.allow_internal_format = True
        w13_nz = torch_npu.npu_format_cast(q13.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        w2_nz = torch_npu.npu_format_cast(q2.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        del q13, q2
        fmt13 = int(torch_npu.get_npu_format(w13_nz))
        fmt2 = int(torch_npu.get_npu_format(w2_nz))
        if fmt13 in (0, 2) or fmt2 in (0, 2):
            continue
        mod.w13_weight = Parameter(w13_nz, requires_grad=False)
        mod.w2_weight = Parameter(w2_nz, requires_grad=False)
        mod._mtp_w8a8_w13_scale = s13.contiguous()
        mod._mtp_w8a8_w2_scale = s2.contiguous()
        mod._mtp_w8a8_moe = True
        i8_bytes = w13_nz.nbytes + w2_nz.nbytes + s13.nbytes + s2.nbytes
        converted += 1
        logger.info(
            "[MTP-MOE-W8A8-NZ] Ready w13=%s fmt=%d w2=%s fmt=%d freed=%.1fMB",
            tuple(w13_nz.shape),
            fmt13,
            tuple(w2_nz.shape),
            fmt2,
            (bf16_bytes - i8_bytes) / 1e6,
        )
    if converted > 0:
        mtp_model._mtp_w8a8_moe_done = True
        gc.collect()
        torch.npu.empty_cache()
        return True
    return False


def _make_noop_o_proj(hidden_size: int):
    import torch

    class _NoOpOProj(torch.nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self._hidden_size = int(width)

        def forward(self, x: torch.Tensor):
            return x.new_zeros((x.shape[0], self._hidden_size)), None

    return _NoOpOProj(hidden_size)


def _prune_dead_mtp_mlp(mtp_model: Any) -> bool:
    if not is_prefill_mtp_attn_only_active():
        return False
    if getattr(mtp_model.model, "num_mtp_layers", 1) != 1:
        return False
    import torch

    kv_only = prefill_mtp_kv_only()
    freed = 0
    for layer in mtp_model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        for p in list(mlp.parameters()):
            freed += p.numel() * p.element_size()
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        for _b_name, buf in list(mlp.named_buffers()):
            if isinstance(buf, torch.Tensor) and buf.numel() > 0:
                freed += buf.numel() * buf.element_size()
                buf.data = torch.empty(0, dtype=buf.dtype, device=buf.device)
        layer.mlp = torch.nn.Identity()
        if kv_only:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                attn._o31_kv_only = True
                idxr = getattr(attn, "indexer", None)
                if idxr is not None and hasattr(idxr, "skip_topk"):
                    idxr.skip_topk = True
                o_proj = getattr(attn, "o_proj", None)
                if o_proj is not None and not getattr(o_proj, "_is_prefill_mtp_noop", False):
                    for p in list(o_proj.parameters()):
                        freed += p.numel() * p.element_size()
                        p.data = torch.empty(0, dtype=p.dtype, device=p.device)
                    noop = _make_noop_o_proj(getattr(mtp_model.model, "hidden_size", 2048))
                    noop._is_prefill_mtp_noop = True
                    attn.o_proj = noop
                    logger.info("[PREFILL-MTP-KV-ONLY] Enabled KV-only QSA skip and pruned o_proj")
    for attr in ("moe_modules", "expert_weights", "num_moe_layers"):
        obj = getattr(mtp_model, attr, None)
        if isinstance(obj, list):
            obj.clear()
    if freed > 0:
        gc.collect()
        torch.npu.empty_cache()
        logger.info(
            "[PREFILL-MTP-ATTN-ONLY] Pruned dead MTP MLP weights freed=%.1fMB (KV-cache bit-exact)",
            freed / 1e6,
        )
    return True


def run_prefill_mtp_attn_only(
    predictor: Any,
    input_ids: Any,
    positions: Any,
    hidden_states: Any,
    inputs_embeds: Any,
):
    """Run attention-only MTP forward on pure kv_producer nodes."""
    global _O31_HIT_LOGGED
    import torch
    from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

    hc_count = predictor.hc_count
    hidden_size = predictor.hidden_size
    assert hidden_states is not None
    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = predictor.embed_input_ids(input_ids)
    inputs_embeds = predictor.pre_fc_norm_embedding(inputs_embeds)
    inputs_embeds = predictor.fc_embedding(inputs_embeds)
    num_tokens = hidden_states.shape[0]
    hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
    hidden_states = predictor.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(num_tokens, hc_count, hidden_size)
    hidden_states = predictor.fc_hidden(hidden_states.reshape(-1, hidden_size)).view(num_tokens, hc_count, hidden_size)
    hidden_states = (inputs_embeds.unsqueeze(-2) + hidden_states).flatten(-2)

    layer = predictor.layers[0]
    if predictor.use_hc_sequence_parallel:
        hidden_states = sp_shard(hidden_states)
    _, block_input, _ = layer.attn_hyper_connection.mix(hidden_states)
    if layer.use_hc_sequence_parallel:
        block_input = sp_all_gather(block_input)[: positions.shape[-1]]
    _ = layer.self_attn(hidden_states=block_input, positions=positions)
    if not _O31_HIT_LOGGED:
        _O31_HIT_LOGGED = True
        logger.info("[PREFILL-MTP-ATTN-ONLY] Active attn_only_early_exit num_tokens=%d", num_tokens)
    out_n = positions.shape[-1]
    sample_h = torch.zeros((out_n, hidden_size), dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    multi_h = torch.zeros((out_n, hc_count * hidden_size), dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    return sample_h, multi_h


def process_mtp_opt_weights(mtp_model: Any) -> None:
    """Apply enabled opt-in MTP weight transforms after checkpoint loading."""
    pruned = _prune_dead_mtp_mlp(mtp_model)
    predictor = getattr(mtp_model, "model", None)
    if predictor is not None:
        predictor._prefill_mtp_attn_only = pruned
    if pruned:
        return
    _quantize_mtp_routed_experts(mtp_model)
    if mtp_trunc_vocab_map():
        _ensure_trunc_lm_head(mtp_model)
    elif mtp_w8a8_lm_head():
        _ensure_quant_lm_head(mtp_model)


def maybe_compute_mtp_opt_logits(mtp_model: Any, hidden_states: Any):
    """Return opt-in MTP logits (Prefill zero or W8A8 FRACTAL_NZ), or None for Stock."""
    global _O30A_HIT_LOGGED
    if is_prefill_mtp_attn_only_active() and getattr(mtp_model.model, "num_mtp_layers", 1) == 1:
        import torch

        org_v = mtp_model.logits_processor.org_vocab_size
        return torch.zeros((hidden_states.shape[0], org_v), dtype=hidden_states.dtype, device=hidden_states.device)
    pair = _ensure_quant_lm_head(mtp_model)
    if pair is None:
        return None
    import torch

    if (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and hidden_states.shape[0] > 0
        and hidden_states.shape[1] == pair[0].shape[0]
    ):
        if not _O30A_HIT_LOGGED:
            _O30A_HIT_LOGGED = True
            logger.info("[MTP-LMHEAD-W8A8-NZ] Active M=%d K=%d", hidden_states.shape[0], hidden_states.shape[1])
        logits = torch.ops.vllm.qwen4_mtp_lmhead_w8a8_nz(hidden_states, pair[0], pair[1])
        org_v = mtp_model.logits_processor.org_vocab_size
        return logits[:, :org_v] if logits.shape[-1] != org_v else logits
    return None


def maybe_get_trunc_top_tokens(mtp_model: Any, hidden_states: Any):
    """Return opt-in truncated-vocab W8A8 FRACTAL_NZ top token IDs, or None."""
    global _O34_HIT_LOGGED
    triple = _ensure_trunc_lm_head(mtp_model)
    if triple is None:
        return None
    import torch

    if (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and hidden_states.shape[0] > 0
        and hidden_states.shape[1] == triple[0].shape[0]
    ):
        if not _O34_HIT_LOGGED:
            _O34_HIT_LOGGED = True
            logger.info("[MTP-TRUNC-VOCAB] Active M=%d K=%d", hidden_states.shape[0], hidden_states.shape[1])
        return torch.ops.vllm.qwen4_mtp_trunc_top_tokens(hidden_states, triple[0], triple[1], triple[2])
    return None


class MtpUnpackForwardMixin:
    """Unpack external MTP hidden buffer without duplicating forward() overrides in model.py."""

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        out = super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        inner = getattr(getattr(self, "language_model", None), "model", None) or getattr(self, "model", None)
        if inner is None:
            return out
        return unpack_mtp_hidden_buffer(
            inner,
            out,
            enabled=bool(getattr(inner, "_mtp_buf_outside_compile", False)),
        )
