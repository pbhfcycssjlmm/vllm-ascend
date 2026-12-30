# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in zero-D2H-sync greedy argmax fastpaths for MRV2 Sampler & RejectionSampler.

When ``VLLM_ASCEND_GREEDY_SAMPLER_FASTPATH=1`` (default OFF) and every request
in the current step has ``temperature == 0.0`` (checked on CPU via
``sampling_states.temperature.np[idx_mapping_np]``, zero device sync) and no
top-k/top-p/probabilistic/watermarking/entropy-verify options apply, bypass the
multi-stage probabilistic Triton histograms and execute native ``torch.argmax``
plus a single-launch Triton greedy verification kernel (100% bit-exact).
"""

from __future__ import annotations

from typing import Any

from vllm_ascend.models.qwen4_exp.opt_config import greedy_sampler_fastpath

try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except Exception:
    HAS_TRITON = False
    tl = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]


if HAS_TRITON and triton is not None:

    @triton.jit
    def _greedy_rejection_verify_kernel(
        sampled_ptr,
        sampled_stride,
        num_sampled_ptr,
        target_argmax_ptr,
        draft_sampled_ptr,
        cu_num_logits_ptr,
    ):
        req_idx = tl.program_id(0).to(tl.int64)
        start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
        end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
        num_tokens = end_idx - start_idx

        accepted = True
        num_out = tl.full((), 0, tl.int32)
        for i in range(num_tokens - 1):
            if accepted:
                logit_idx = start_idx + i
                target_tok = tl.load(target_argmax_ptr + logit_idx)
                draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, target_tok)
                num_out += 1
                accepted = (draft_tok >= 0) & (target_tok == draft_tok)
        if accepted and num_tokens > 0:
            bonus_tok = tl.load(target_argmax_ptr + end_idx - 1)
            tl.store(sampled_ptr + req_idx * sampled_stride + num_tokens - 1, bonus_tok)
            num_out += 1
        tl.store(num_sampled_ptr + req_idx, num_out)


def greedy_rejection_verify_reference(
    target_argmax: list[int],
    draft_sampled: list[int],
    cu_num_logits: list[int],
    num_speculative_steps: int,
) -> tuple[list[list[int]], list[int]]:
    """Pure-Python reference matching ``_greedy_rejection_verify_kernel`` bit-for-bit."""
    num_reqs = len(cu_num_logits) - 1
    width = num_speculative_steps + 1
    sampled: list[list[int]] = [[-1] * width for _ in range(num_reqs)]
    num_sampled: list[int] = [0] * num_reqs
    for req_idx in range(num_reqs):
        start_idx = int(cu_num_logits[req_idx])
        end_idx = int(cu_num_logits[req_idx + 1])
        num_tokens = end_idx - start_idx
        accepted = True
        num_out = 0
        for i in range(max(num_tokens - 1, 0)):
            if accepted:
                logit_idx = start_idx + i
                target_tok = int(target_argmax[logit_idx])
                draft_tok = int(draft_sampled[logit_idx + 1])
                sampled[req_idx][i] = target_tok
                num_out += 1
                accepted = (draft_tok >= 0) and (target_tok == draft_tok)
        if accepted and num_tokens > 0:
            sampled[req_idx][num_tokens - 1] = int(target_argmax[end_idx - 1])
            num_out += 1
        num_sampled[req_idx] = num_out
    return sampled, num_sampled


def can_use_greedy_sampler_fastpath(
    temperatures_np: Any,
    idx_mapping_np: Any,
    *,
    top_k: Any,
    top_p: Any,
    use_fused_sampler: bool,
) -> bool:
    """Return True when all active rows are strictly greedy (temperature == 0.0)."""
    if use_fused_sampler or top_k is not None or top_p is not None:
        return False
    if getattr(idx_mapping_np, "size", 0) <= 0:
        return False
    temps = temperatures_np[idx_mapping_np]
    return not bool((temps != 0.0).any())


def can_use_greedy_rejection_fastpath(
    rejection_sampler: Any,
    draft_logits: Any,
    idx_mapping_np: Any,
    *,
    enable_entropy_verify: bool,
) -> bool:
    """Return True when MRV2 RejectionSampler can run the bit-exact greedy fastpath."""
    if (
        draft_logits is not None
        or getattr(rejection_sampler, "use_block_verification", False)
        or getattr(rejection_sampler, "synthetic_conditional_rates", None) is not None
        or getattr(rejection_sampler, "watermark_key", None) is not None
        or getattr(rejection_sampler, "fly_window_size", 0) != 0
        or enable_entropy_verify
    ):
        return False
    if getattr(idx_mapping_np, "size", 0) <= 0:
        return False
    temps = rejection_sampler.sampler.sampling_states.temperature.np[idx_mapping_np]
    return not bool((temps != 0.0).any())


def greedy_rejection_verify(
    processed_logits: Any,
    draft_sampled: Any,
    cu_num_logits: Any,
    num_speculative_steps: int,
) -> tuple[Any, Any]:
    """Run single-launch Triton greedy verification (bit-exact with reference)."""
    import torch

    num_reqs = cu_num_logits.shape[0] - 1
    sampled = draft_sampled.new_empty((num_reqs, num_speculative_steps + 1), dtype=torch.int64)
    num_sampled = sampled.new_empty((num_reqs,), dtype=torch.int32)
    if num_reqs == 0 or processed_logits.shape[0] == 0:
        num_sampled.zero_()
        return sampled, num_sampled
    target_argmax = torch.argmax(processed_logits, dim=-1).contiguous()
    if HAS_TRITON and triton is not None and processed_logits.device.type != "cpu":
        _greedy_rejection_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            target_argmax,
            draft_sampled,
            cu_num_logits,
            num_warps=1,
        )
        return sampled, num_sampled
    ref_sampled, ref_num = greedy_rejection_verify_reference(
        target_argmax.tolist(),
        draft_sampled.tolist(),
        cu_num_logits.tolist(),
        num_speculative_steps,
    )
    sampled.copy_(torch.tensor(ref_sampled, dtype=torch.int64, device=sampled.device))
    num_sampled.copy_(torch.tensor(ref_num, dtype=torch.int32, device=num_sampled.device))
    return sampled, num_sampled


def _entropy_verify_enabled() -> bool:
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        return bool(get_ascend_config().rejection_sampler_config.enable_entropy_verify)
    except Exception:
        return False


def apply_greedy_sampler_patch(
    sampler_cls: Any = None,
    rejection_sampler_cls: Any = None,
    *,
    argmax_fn: Any = None,
    verify_fn: Any = None,
    entropy_verify_fn: Any = None,
) -> bool:
    """Idempotently wrap MRV2 Sampler._sample_random and RejectionSampler._verify.

    Remains a 100% transparent pass-through unless
    ``VLLM_ASCEND_GREEDY_SAMPLER_FASTPATH=1`` is explicitly set.
    """
    if sampler_cls is None or rejection_sampler_cls is None:
        try:
            from vllm.v1.worker.gpu.sample.sampler import Sampler
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

            sampler_cls = sampler_cls or Sampler
            rejection_sampler_cls = rejection_sampler_cls or RejectionSampler
        except Exception:
            return False

    if getattr(sampler_cls, "_vllm_ascend_greedy_fastpath_patched", False) and getattr(
        rejection_sampler_cls, "_vllm_ascend_greedy_fastpath_patched", False
    ):
        return True

    orig_sample_random = sampler_cls._sample_random
    orig_verify = rejection_sampler_cls._verify
    resolve_entropy = entropy_verify_fn or _entropy_verify_enabled
    run_verify = verify_fn or greedy_rejection_verify

    def _run_argmax(logits: Any) -> Any:
        if argmax_fn is not None:
            return argmax_fn(logits)
        import torch

        return torch.argmax(logits, dim=-1)

    def _ascend_sample_random(
        self: Any,
        processed_logits: Any,
        expanded_idx_mapping: Any,
        idx_mapping_np: Any,
        pos: Any,
        top_k: Any,
        top_p: Any,
        *rest: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        # Support both 7-arg upstream Sampler._sample_random (no has_topp_only_rows)
        # and 8-arg variants (has_topp_only_rows, use_fused_sampler).
        if "use_fused_sampler" in kwargs:
            use_fused_sampler = bool(kwargs["use_fused_sampler"])
        elif rest:
            use_fused_sampler = bool(rest[-1])
        else:
            use_fused_sampler = False
        if greedy_sampler_fastpath() and can_use_greedy_sampler_fastpath(
            self.sampling_states.temperature.np,
            idx_mapping_np,
            top_k=top_k,
            top_p=top_p,
            use_fused_sampler=use_fused_sampler,
        ):
            return _run_argmax(processed_logits), processed_logits
        return orig_sample_random(
            self,
            processed_logits,
            expanded_idx_mapping,
            idx_mapping_np,
            pos,
            top_k,
            top_p,
            *rest,
            **kwargs,
        )

    def _ascend_rejection_verify(
        self: Any,
        logits: Any,
        draft_logits: Any,
        draft_sampled: Any,
        pos: Any,
        cu_num_logits: Any,
        idx_mapping: Any,
        idx_mapping_np: Any,
        expanded_idx_mapping: Any,
        expanded_local_pos: Any,
        seq_lens_upper_bound_np: Any,
    ) -> tuple[Any, Any, Any]:
        if greedy_sampler_fastpath() and can_use_greedy_rejection_fastpath(
            self,
            draft_logits,
            idx_mapping_np,
            enable_entropy_verify=resolve_entropy(),
        ):
            processed_logits = self.sampler.apply_sampling_params(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                draft_sampled,
                expanded_local_pos,
                seq_lens_upper_bound_np,
            )
            sampled, num_sampled = run_verify(
                processed_logits,
                draft_sampled,
                cu_num_logits,
                self.num_speculative_steps,
            )
            if getattr(self.sampler, "trace_replay_state", None) is not None:
                self.sampler.trace_replay_state.apply_trace_to_verified(
                    sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
                )
            return processed_logits, sampled, num_sampled
        return orig_verify(
            self,
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )

    sampler_cls._sample_random = _ascend_sample_random
    rejection_sampler_cls._verify = _ascend_rejection_verify
    sampler_cls._vllm_ascend_greedy_fastpath_patched = True
    rejection_sampler_cls._vllm_ascend_greedy_fastpath_patched = True
    return True


if HAS_TRITON:
    apply_greedy_sampler_patch()
