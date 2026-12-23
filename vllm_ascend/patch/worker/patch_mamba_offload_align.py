# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in Turn-1 Mamba offload replay boundary alignment patch for upstream vLLM.

Prior Art & Attribution:
  Builds on upstream vLLM issue/PR ``vllm-project/vllm#58413`` (partial-tail
  Mamba handoff alignment) by extending Turn-1 boundary alignment to full-chunk
  offloading when ``blocks_per_chunk > 1`` and ``prefix_cache_retention_interval``
  is sparse (default 0).

Strictly opt-in via ``VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`` (default OFF).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
import inspect
import logging
from typing import Any

from vllm_ascend.models.qwen4_exp.opt_config import mamba_offload_replay_align

logger = logging.getLogger(__name__)
_LOGGED_HIT = False


def align_mamba_offload_replay_boundary(
    scheduler: Any,
    req_status: Any,
    num_hit_tokens: int | None,
    *,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Pin an offload-aligned Mamba replay boundary on cold Turn-1 requests."""
    global _LOGGED_HIT
    if not mamba_offload_replay_align(env=env):
        return None
    if num_hit_tokens is None or req_status is None:
        return None
    align_size = getattr(scheduler, "_mamba_align_size", None)
    blocks_per_chunk = getattr(getattr(scheduler, "config", None), "blocks_per_chunk", 1)
    can_write = bool(getattr(getattr(scheduler, "access_mode", None), "can_write", False))
    req = getattr(req_status, "req", None)
    if (
        align_size is None
        or align_size <= 0
        or blocks_per_chunk <= 1
        or not can_write
        or req is None
        or getattr(req, "shared_prefix_boundary", None) != 0
    ):
        return None
    register_fn = getattr(scheduler, "_maybe_register_shared_prefix_junction", None)
    if not callable(register_fn):
        return None
    offload_replay = (max(int(req.num_prompt_tokens) - 1, 0) // align_size) * align_size
    if offload_replay <= 0:
        return None
    register_fn(req_status, offload_replay, num_hit_tokens)
    if not _LOGGED_HIT:
        _LOGGED_HIT = True
        logger.info(
            "[MAMBA-OFFLOAD-ALIGN] Active align_size=%d blocks_per_chunk=%d replay=%d",
            align_size,
            blocks_per_chunk,
            offload_replay,
        )
    return offload_replay


def _find_req_status_lookup_method(scheduler_cls: type) -> str | None:
    for name, member in vars(scheduler_cls).items():
        if name in ("get_num_new_matched_tokens", "_maybe_register_shared_prefix_junction"):
            continue
        func = getattr(member, "__func__", member)
        code = getattr(func, "__code__", None)
        if code is None or "_maybe_register_shared_prefix_junction" not in code.co_names:
            continue
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            continue
        if "req_status" in params:
            return name
    return None


def apply_mamba_offload_align_patch(scheduler_cls: type | None = None) -> bool:
    """Idempotently wrap ``OffloadingConnectorScheduler`` with opt-in Mamba alignment."""
    if scheduler_cls is None:
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
                OffloadingConnectorScheduler,
            )

            scheduler_cls = OffloadingConnectorScheduler
        except ImportError:
            return False

    if getattr(scheduler_cls, "_vllm_ascend_mamba_offload_align_patched", False):
        return True

    helper_name = _find_req_status_lookup_method(scheduler_cls)
    if helper_name is not None:
        orig_helper = getattr(scheduler_cls, helper_name)
        sig = inspect.signature(orig_helper)

        @wraps(orig_helper)
        def _wrapped_helper(self: Any, *args: Any, **kwargs: Any):
            num_hit_tokens = orig_helper(self, *args, **kwargs)
            if mamba_offload_replay_align() and num_hit_tokens is not None:
                bound = sig.bind(self, *args, **kwargs)
                req_status = bound.arguments.get("req_status")
                align_mamba_offload_replay_boundary(self, req_status, num_hit_tokens)
            return num_hit_tokens

        setattr(scheduler_cls, helper_name, _wrapped_helper)
    elif hasattr(scheduler_cls, "get_num_new_matched_tokens"):
        orig_match = scheduler_cls.get_num_new_matched_tokens

        @wraps(orig_match)
        def _wrapped_get_num_new_matched_tokens(self: Any, request: Any, num_computed_tokens: int):
            num_external, load_async = orig_match(self, request, num_computed_tokens)
            if mamba_offload_replay_align() and num_external is not None:
                req_status = getattr(self, "_req_status", {}).get(getattr(request, "request_id", None))
                align_mamba_offload_replay_boundary(self, req_status, num_computed_tokens + num_external)
            return num_external, load_async

        scheduler_cls.get_num_new_matched_tokens = _wrapped_get_num_new_matched_tokens  # type: ignore[method-assign]
    else:
        return False

    scheduler_cls._vllm_ascend_mamba_offload_align_patched = True  # type: ignore[attr-defined]
    return True


apply_mamba_offload_align_patch()
