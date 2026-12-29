# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in MRV2 platform/scheduler integration for dynamic MTP depth control.

Strictly a no-op when ``VLLM_ASCEND_DYNAMIC_MTP`` is unset/false. When enabled
on supported configurations (DP=1 or non-MoE, DCP=1), this patch:
1. Registers every dynamically reachable decode query length (including ``q=1``
   for ``k=0``) in ``VllmConfig.get_decode_cudagraph_query_lens`` so target and
   draft prefill FULL ACLGraphs are pre-captured at startup with zero switch tax.
2. Hooks ``Scheduler.__init__``, ``Scheduler._update_after_schedule``, and
   ``Scheduler.update_from_output`` to drive ``DynamicMTPController`` in lockstep
   with both synchronous and asynchronous scheduling.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from vllm_ascend.worker.v2.spec_decode.dynamic_mtp import (
    DynamicMTPConfig,
    DynamicMTPController,
    _normalize_schedule,
    build_default_schedule,
    expand_decode_query_lens,
)

logger = logging.getLogger(__name__)
_PATCH_MARK = "_ascend_dynamic_mtp_patched"


def is_dynamic_mtp_supported_for_config(vllm_config: Any) -> tuple[bool, str]:
    """Validate whether dynamic MTP is safe for this VllmConfig."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False, "no_speculative_config"
    max_k = getattr(spec, "num_speculative_tokens", None) or 0
    if max_k <= 0:
        return False, "zero_spec_tokens"
    if getattr(spec, "prefill_context_kv_only", False) or getattr(spec, "prefill_skip_draft_verification", False):
        return False, "prefill_only_spec_disabled"

    parallel = getattr(vllm_config, "parallel_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    dp_size = getattr(parallel, "data_parallel_size", 1) if parallel is not None else 1
    dcp_size = getattr(parallel, "decode_context_parallel_size", 1) if parallel is not None else 1
    is_moe = bool(getattr(model_cfg, "is_moe", False)) if model_cfg is not None else False
    if dp_size > 1 and is_moe:
        return False, "dp_moe_unsupported"
    if dcp_size > 1:
        return False, "dcp_unsupported"
    return True, "ok"


def _allow_heterogeneous_per_req_skip(vllm_config: Any) -> bool:
    """Allow per-request heterogeneous skipping only when FULL uniform decode graphs are inactive."""
    comp = getattr(vllm_config, "compilation_config", None)
    cg_mode = getattr(comp, "cudagraph_mode", None)
    if cg_mode is None:
        return True
    has_full = getattr(cg_mode, "has_full_cudagraphs", None)
    if callable(has_full) and has_full():
        spec = getattr(vllm_config, "speculative_config", None)
        return bool(getattr(spec, "enable_adaptive_verification", False))
    return True


def _resolve_base_schedule(vllm_config: Any, cfg: DynamicMTPConfig) -> tuple[tuple[int, int, int], ...]:
    if cfg.schedule:
        return cfg.schedule
    spec = getattr(vllm_config, "speculative_config", None)
    raw = getattr(spec, "num_speculative_tokens_per_batch_size", None) if spec is not None else None
    if raw:
        return _normalize_schedule(raw)
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = getattr(sched_cfg, "max_num_seqs", 1) if sched_cfg is not None else 1
    max_k = getattr(spec, "num_speculative_tokens", 0) or 0
    return build_default_schedule(max_num_seqs, max_k)


def _is_multimodal_request(request: Any) -> bool:
    return bool(getattr(request, "has_encoder_inputs", False) or getattr(request, "mm_features", None))


def _is_prefill_request(request: Any) -> bool:
    if getattr(request, "is_prefill_chunk", False):
        return True
    prompt_len = getattr(request, "num_prompt_tokens", 0)
    computed = getattr(request, "num_computed_tokens", 0)
    return bool(prompt_len and computed < prompt_len)


def apply_dynamic_mtp_to_query_lens(
    vllm_config: Any,
    base_query_lens: dict[int, int],
    decode_query_len: int,
    cfg: DynamicMTPConfig | None = None,
) -> dict[int, int]:
    """Expand decode query lengths when opt-in dynamic MTP is active and supported."""
    resolved_cfg = DynamicMTPConfig.from_env() if cfg is None else cfg
    if not resolved_cfg.enabled:
        return base_query_lens
    supported, _ = is_dynamic_mtp_supported_for_config(vllm_config)
    if not supported:
        return base_query_lens
    spec = vllm_config.speculative_config
    max_k = int(spec.num_speculative_tokens)
    num_new_sampled = max(1, int(decode_query_len) - max_k)
    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    schedule = _resolve_base_schedule(vllm_config, resolved_cfg)
    # When upstream had no dynamic schedule, base_query_lens holds the static
    # {K_max+1: max_num_seqs} entry. Drop that unscheduled ceiling when our
    # schedule caps higher k to smaller batch sizes so we don't waste graph HBM.
    upstream_dynamic = bool(getattr(spec, "num_speculative_tokens_per_batch_size", None))
    effective_base = base_query_lens if upstream_dynamic else {}
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    capture_req_sizes = getattr(comp_cfg, "decode_cudagraph_capture_request_sizes", None) if comp_cfg else None
    return expand_decode_query_lens(
        effective_base,
        max_num_seqs,
        max_k,
        num_new_sampled_tokens=num_new_sampled,
        schedule=schedule,
        capture_request_sizes=capture_req_sizes,
    )


def apply_dynamic_mtp_scheduler_step(
    scheduler: Any,
    scheduler_output: Any,
    *,
    before_update: bool,
) -> None:
    """Drive DynamicMTPController inside Scheduler._update_after_schedule."""
    controller: DynamicMTPController | None = getattr(scheduler, "_ascend_dynamic_mtp_controller", None)
    if controller is None:
        return
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    if not scheduled or getattr(scheduler_output, "total_num_scheduled_tokens", 0) <= 0:
        return
    requests = getattr(scheduler, "requests", {}) or {}
    if before_update:
        if getattr(scheduler_output, "skip_drafts", False):
            scheduler_output.num_spec_tokens_to_schedule = 0
            return
        num_mm_reqs = 0
        has_prefill = False
        for req_id in scheduled:
            req = requests.get(req_id)
            if req is None:
                continue
            if _is_multimodal_request(req):
                num_mm_reqs += 1
            if _is_prefill_request(req):
                has_prefill = True
        encoder_inputs = getattr(scheduler_output, "scheduled_encoder_inputs", None) or {}
        decision = controller.decide_step_k(
            num_reqs=len(scheduled),
            total_scheduled_tokens=int(scheduler_output.total_num_scheduled_tokens),
            has_prefill=has_prefill,
            num_encoder_inputs=len(encoder_inputs),
            num_mm_reqs=num_mm_reqs,
        )
        scheduler_output.num_spec_tokens_to_schedule = decision.num_spec_tokens
        return

    # Post-update: optional per-request skip (strictly non-FULL graph mode only).
    allow_hetero = bool(getattr(scheduler, "_ascend_dynamic_mtp_allow_heterogeneous", False))
    if not (allow_hetero and controller.config.per_req_skip_low_accept):
        return
    if getattr(scheduler_output, "num_spec_tokens_to_schedule", 0) <= 0:
        return
    req_is_mm = {req_id: _is_multimodal_request(requests[req_id]) for req_id in scheduled if req_id in requests}
    mask = controller.select_per_req_spec_mask(scheduled.keys(), req_is_mm, allow_heterogeneous=True)
    for req_id, keep_spec in mask.items():
        if not keep_spec and req_id in requests and getattr(requests[req_id], "spec_token_ids", None):
            requests[req_id].spec_token_ids = []


def observe_dynamic_mtp_scheduler_output(
    scheduler: Any,
    scheduler_output: Any,
    model_runner_output: Any,
) -> None:
    """Feed verified draft outcomes from Scheduler.update_from_output into controller."""
    controller: DynamicMTPController | None = getattr(scheduler, "_ascend_dynamic_mtp_controller", None)
    if controller is None:
        return
    sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    req_ids = getattr(model_runner_output, "req_ids", None) or ()
    sampled = getattr(model_runner_output, "sampled_token_ids", None) or ()
    observations: list[tuple[str, int, int]] = []
    if sched_spec and req_ids and sampled:
        for req_id, gen_tokens in zip(req_ids, sampled):
            spec_ids = sched_spec.get(req_id)
            if not spec_ids:
                continue
            drafted = len(spec_ids)
            accepted = max(0, len(gen_tokens) - 1) if gen_tokens else 0
            observations.append((req_id, drafted, min(accepted, drafted)))
    finished = getattr(scheduler_output, "finished_req_ids", None) or ()
    if observations or finished:
        controller.observe_verification(observations, finished_req_ids=finished)


def _init_scheduler_dynamic_mtp(scheduler: Any, cfg: DynamicMTPConfig | None = None) -> None:
    resolved_cfg = DynamicMTPConfig.from_env() if cfg is None else cfg
    scheduler._ascend_dynamic_mtp_controller = None
    scheduler._ascend_dynamic_mtp_allow_heterogeneous = False
    if not resolved_cfg.enabled:
        return
    vllm_config = getattr(scheduler, "vllm_config", None)
    if vllm_config is None:
        return
    supported, reason = is_dynamic_mtp_supported_for_config(vllm_config)
    if not supported:
        logger.warning(
            "[DYNAMIC-MTP] Disabled for current configuration (%s); keeping static speculative decoding.",
            reason,
        )
        return
    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    max_k = int(vllm_config.speculative_config.num_speculative_tokens)
    base_schedule = _resolve_base_schedule(vllm_config, resolved_cfg)
    controller = DynamicMTPController(
        resolved_cfg,
        max_num_seqs=max_num_seqs,
        max_spec_tokens=max_k,
        base_schedule=base_schedule,
    )
    allow_hetero = _allow_heterogeneous_per_req_skip(vllm_config)
    if resolved_cfg.per_req_skip_low_accept and not allow_hetero:
        logger.warning(
            "[DYNAMIC-MTP] per_req_skip_low_accept disabled under FULL ACLGraph mode "
            "to prevent uniform decode graph misses; using step-level uniform depth."
        )
    scheduler._ascend_dynamic_mtp_controller = controller
    scheduler._ascend_dynamic_mtp_allow_heterogeneous = allow_hetero
    # Disable upstream pad_spec_decode (scheduler.py) so 1-token arrivals are
    # never force-padded to 1 + K_max during k=0 steps.
    if getattr(scheduler, "dynamic_sd_lookup", None) is None:
        scheduler.dynamic_sd_lookup = list(controller._dense_schedule)
    logger.info(
        "[DYNAMIC-MTP] Active (max_k=%d, schedule=%s, hysteresis=%d, hold=%d, mm_thresh=%.2f, min_acc=%.2f, hetero=%s)",
        max_k,
        controller.schedule,
        resolved_cfg.hysteresis_reqs,
        resolved_cfg.min_hold_steps,
        resolved_cfg.mm_ratio_threshold,
        resolved_cfg.min_accept_rate,
        allow_hetero and resolved_cfg.per_req_skip_low_accept,
    )


def install_dynamic_mtp_patches(
    vllm_config_cls: Any = None,
    scheduler_cls: Any = None,
    async_scheduler_cls: Any = None,
) -> bool:
    """Install idempotent opt-in dynamic MTP hooks on VllmConfig & Scheduler classes."""
    if vllm_config_cls is None:
        from vllm.config import VllmConfig

        vllm_config_cls = VllmConfig
    if scheduler_cls is None:
        from vllm.v1.core.sched.scheduler import Scheduler

        scheduler_cls = Scheduler
    if async_scheduler_cls is None:
        try:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler

            async_scheduler_cls = AsyncScheduler
        except ImportError:
            async_scheduler_cls = None

    orig_qlen = getattr(vllm_config_cls, "get_decode_cudagraph_query_lens", None)
    if orig_qlen is not None and not getattr(orig_qlen, _PATCH_MARK, False):

        def _wrapped_get_decode_cudagraph_query_lens(
            self: Any,
            decode_query_len: int,
            _orig: Any = orig_qlen,
        ) -> dict[int, int]:
            base = _orig(self, decode_query_len)
            return apply_dynamic_mtp_to_query_lens(self, base, decode_query_len)

        setattr(_wrapped_get_decode_cudagraph_query_lens, _PATCH_MARK, True)
        vllm_config_cls.get_decode_cudagraph_query_lens = _wrapped_get_decode_cudagraph_query_lens

    orig_init = getattr(scheduler_cls, "__init__", None)
    if orig_init is not None and not getattr(orig_init, _PATCH_MARK, False):

        def _wrapped_sched_init(self: Any, *args: Any, _orig: Any = orig_init, **kwargs: Any) -> None:
            _orig(self, *args, **kwargs)
            _init_scheduler_dynamic_mtp(self)

        setattr(_wrapped_sched_init, _PATCH_MARK, True)
        scheduler_cls.__init__ = _wrapped_sched_init

    orig_update_after = getattr(scheduler_cls, "_update_after_schedule", None)
    if orig_update_after is not None and not getattr(orig_update_after, _PATCH_MARK, False):

        def _wrapped_update_after_schedule(
            self: Any,
            scheduler_output: Any,
            _orig: Any = orig_update_after,
        ) -> Any:
            apply_dynamic_mtp_scheduler_step(self, scheduler_output, before_update=True)
            return _orig(self, scheduler_output)

        setattr(_wrapped_update_after_schedule, _PATCH_MARK, True)
        scheduler_cls._update_after_schedule = _wrapped_update_after_schedule

    if async_scheduler_cls is not None:
        orig_async_update = getattr(async_scheduler_cls, "_update_after_schedule", None)
        if orig_async_update is not None and not getattr(orig_async_update, _PATCH_MARK, False):

            def _wrapped_async_update_after(
                self: Any,
                scheduler_output: Any,
                _orig: Any = orig_async_update,
            ) -> Any:
                res = _orig(self, scheduler_output)
                apply_dynamic_mtp_scheduler_step(self, scheduler_output, before_update=False)
                return res

            setattr(_wrapped_async_update_after, _PATCH_MARK, True)
            async_scheduler_cls._update_after_schedule = _wrapped_async_update_after

    orig_update_drafts = getattr(scheduler_cls, "update_draft_token_ids", None)
    if orig_update_drafts is not None and not getattr(orig_update_drafts, _PATCH_MARK, False):

        def _wrapped_update_draft_token_ids(
            self: Any,
            draft_token_ids: Any,
            _orig: Any = orig_update_drafts,
        ) -> Any:
            res = _orig(self, draft_token_ids)
            controller = getattr(self, "_ascend_dynamic_mtp_controller", None)
            if (
                controller is not None
                and getattr(self, "_ascend_dynamic_mtp_allow_heterogeneous", False)
                and controller.config.per_req_skip_low_accept
            ):
                req_ids = getattr(draft_token_ids, "req_ids", ()) or ()
                requests = getattr(self, "requests", {}) or {}
                req_is_mm = {r: _is_multimodal_request(requests[r]) for r in req_ids if r in requests}
                mask = controller.select_per_req_spec_mask(req_ids, req_is_mm, allow_heterogeneous=True)
                for req_id, keep in mask.items():
                    if not keep and req_id in requests and getattr(requests[req_id], "spec_token_ids", None):
                        requests[req_id].spec_token_ids = []
            return res

        setattr(_wrapped_update_draft_token_ids, _PATCH_MARK, True)
        scheduler_cls.update_draft_token_ids = _wrapped_update_draft_token_ids

    orig_update_output = getattr(scheduler_cls, "update_from_output", None)
    if orig_update_output is not None and not getattr(orig_update_output, _PATCH_MARK, False):

        def _wrapped_update_from_output(
            self: Any,
            scheduler_output: Any,
            model_runner_output: Any,
            _orig: Any = orig_update_output,
        ) -> Any:
            observe_dynamic_mtp_scheduler_output(self, scheduler_output, model_runner_output)
            return _orig(self, scheduler_output, model_runner_output)

        setattr(_wrapped_update_from_output, _PATCH_MARK, True)
        scheduler_cls.update_from_output = _wrapped_update_from_output

    return True


if DynamicMTPConfig.from_env().enabled:
    with contextlib.suppress(ImportError):
        install_dynamic_mtp_patches()
