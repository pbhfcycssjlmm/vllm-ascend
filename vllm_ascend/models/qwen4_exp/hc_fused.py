# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

from collections.abc import Sequence
from functools import lru_cache
from statistics import median
import time

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.opt_config import (
    hc_decomposed_aclgraph,
    hc_decomposed_force_small_batch,
    hc_decomposed_max_rows,
    hc_decomposed_persistent,
    hc_decomposed_prefill_autocalib_enabled,
    hc_decomposed_prefill_min_rows,
    hc_decomposed_prefill_static_default,
    set_calibrated_hc_prefill_min_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.ops.triton.qwen4_exp.hc_persistent import (
    can_use_hc_persistent_down_silu,
    can_use_hc_persistent_gate_mix,
    can_use_hc_persistent_norm,
    grouped_gemma_rmsnorm_persistent,
    hc_combine_final_norm_persistent,
    hc_down_silu_inject_persistent,
    hc_gate_mix_persistent,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


# Keep the graph-only decomposition within the established Decode/MTP tuning
# range. Larger Prefill batches use the stock TextGatedResidual implementation;
# this is a rollout/performance boundary, not a kernel shape restriction.
_HC_DECOMPOSED_MAX_ROWS = hc_decomposed_max_rows()
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    return get_ascend_device_type() in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}


def _hc_decomposed_scope_active() -> bool:
    # Dynamo traces the graph implementation, not the host capture lifecycle.
    # The caller already checks shape, dtype and prepared NZ weights. Keep the
    # decomposed implementation traceable without reading host ContextVars.
    if torch.compiler.is_compiling():
        return True
    return _in_aclgraph_capture_or_warmup()


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
    use_persistent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
    injection = None
    if use_combine and fuse_down_activation:
        if use_persistent and direct_npu and can_use_hc_persistent_down_silu(down_output, lowrank, hc_count):
            activated, injection = hc_down_silu_inject_persistent(down_output, lowrank, hc_count)
        else:
            activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    gate = F.linear(activated, up)
    if use_persistent and direct_npu and can_use_hc_persistent_gate_mix(normalized, gate, hc_count):
        mixed = hc_gate_mix_persistent(normalized, gate, hc_count)
    else:
        mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
        mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


def _should_use_decomposed_runtime(hidden_states: torch.Tensor, max_rows: int) -> bool:
    if hidden_states.stride(-1) != 1 or hidden_states.shape[0] <= 0:
        return False
    rows = hidden_states.shape[0]
    if _in_aclgraph_capture_or_warmup():
        return max_rows > 0 and rows <= max_rows
    if max_rows > 0 and rows <= max_rows and hc_decomposed_force_small_batch():
        return True
    prefill_min_rows = hc_decomposed_prefill_min_rows()
    return prefill_min_rows > 0 and rows >= prefill_min_rows


def _run_stock_textgr_mix(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    nd_down: torch.Tensor,
    nd_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_down = nd_down[:lowrank] if use_combine else nd_down
    w_gate = nd_down[lowrank : lowrank + hc_count] if use_combine else None
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0),
        w_down,
        nd_up,
        w_gate=w_gate,
        channels=hc_count,
        gamma=gamma,
        eps=eps,
        need_backward=False,
    )
    mixed = outputs[0].squeeze(0)
    injection = outputs[1].squeeze(0) if use_combine else hidden_states.new_empty((0, hc_count))
    return mixed, injection


def _run_decomposed_persistent_textgr_mix(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if can_use_hc_persistent_norm(hidden_states, gamma, hc_count):
        norm = grouped_gemma_rmsnorm_persistent(hidden_states, gamma, eps, hc_count)
    else:
        norm = _grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
    mixed, inj = _textgr_decomposed_mix(
        norm,
        nz_down,
        nz_up,
        lowrank,
        hc_count,
        use_combine,
        fuse_down_activation=True,
        use_persistent=True,
    )
    return mixed, (inj if inj is not None else hidden_states.new_empty((0, hc_count)))


def _qwen4_exp_textgr_nz_mix_dispatch(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    nd_down: torch.Tensor,
    nd_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _should_use_decomposed_runtime(hidden_states, max_rows):
        if hc_decomposed_persistent():
            return _run_decomposed_persistent_textgr_mix(
                hidden_states, gamma, nz_down, nz_up, eps, lowrank, hc_count, use_combine
            )
        norm = _grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
        mixed, inj = _textgr_decomposed_mix(
            norm, nz_down, nz_up, lowrank, hc_count, use_combine,
            fuse_down_activation=True, use_persistent=False,
        )
        return mixed, (inj if inj is not None else hidden_states.new_empty((0, hc_count)))
    return _run_stock_textgr_mix(hidden_states, gamma, nd_down, nd_up, eps, lowrank, hc_count, use_combine)


def _qwen4_exp_textgr_nz_mix_dispatch_fake(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    nd_down: torch.Tensor,
    nd_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gamma, nz_down, nz_up, nd_down, nd_up, eps, lowrank, max_rows
    rows = hidden_states.shape[0]
    return (
        hidden_states.new_empty((rows, hidden_states.shape[1] // hc_count)),
        hidden_states.new_empty((rows if use_combine else 0, hc_count)),
    )


def _qwen4_exp_textgr_nz_combine_mix_dispatch(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    nd_down: torch.Tensor,
    nd_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = hidden_states.shape[0]
    if _should_use_decomposed_runtime(hidden_states, max_rows):
        use_pers = hc_decomposed_persistent()
        if prev_block_output.shape[0] == rows:
            if use_pers and can_use_hc_persistent_norm(
                hidden_states, gamma, hc_count, prev_injection, prev_block_output
            ):
                combined, norm = hc_combine_final_norm_persistent(
                    hidden_states, prev_block_output, prev_injection, gamma, eps, hc_count
                )
            elif rows >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, norm = _hc_combine_final_norm_segmented(
                    hidden_states, prev_block_output, prev_injection, gamma, eps, hc_count
                )
            else:
                combined, norm = _hc_combine_final_norm(
                    hidden_states, prev_block_output, prev_injection, gamma, eps, hc_count
                )
        else:
            combined = combine_final(hidden_states, prev_block_output, prev_injection, hc_count)
            if use_pers and can_use_hc_persistent_norm(combined, gamma, hc_count):
                norm = grouped_gemma_rmsnorm_persistent(combined, gamma, eps, hc_count)
            else:
                norm = _grouped_gemma_rmsnorm(combined, gamma, eps, hc_count)
        mixed, inj = _textgr_decomposed_mix(
            norm, nz_down, nz_up, lowrank, hc_count, use_combine,
            fuse_down_activation=True, use_persistent=use_pers,
        )
        return combined, mixed, (inj if inj is not None else hidden_states.new_empty((0, hc_count)))
    combined = combine_final(hidden_states, prev_block_output, prev_injection, hc_count)
    mixed, inj = _run_stock_textgr_mix(combined, gamma, nd_down, nd_up, eps, lowrank, hc_count, use_combine)
    return combined, mixed, inj


def _qwen4_exp_textgr_nz_combine_mix_dispatch_fake(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    nd_down: torch.Tensor,
    nd_up: torch.Tensor,
    eps: float,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prev_block_output, prev_injection, gamma, nz_down, nz_up, nd_down, nd_up, eps, lowrank, max_rows
    rows = hidden_states.shape[0]
    return (
        torch.empty_like(hidden_states),
        hidden_states.new_empty((rows, hidden_states.shape[1] // hc_count)),
        hidden_states.new_empty((rows if use_combine else 0, hc_count)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_textgr_nz_mix_dispatch",
    op_func=_qwen4_exp_textgr_nz_mix_dispatch,
    fake_impl=_qwen4_exp_textgr_nz_mix_dispatch_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_textgr_nz_combine_mix_dispatch",
    op_func=_qwen4_exp_textgr_nz_combine_mix_dispatch,
    fake_impl=_qwen4_exp_textgr_nz_combine_mix_dispatch_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_down: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_gate: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        # Weight views and derived layouts must not be backed up as buffers
        # during level-2 sleep; prepare_textgr_weights refreshes them on reload.
        self._textgr_down = None
        self._textgr_up = None
        self._textgr_gate = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()
        self._hc_decomposed_aclgraph = hc_decomposed_aclgraph()
        self._hc_decomposed_max_rows = hc_decomposed_max_rows()
        self._hc_decomposed_prefill_min_rows = hc_decomposed_prefill_min_rows()

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def prepare_textgr_nz_weights(self) -> bool:
        """Build an immutable BF16 NZ pair for the A3 decomposed backend."""
        import os as _os

        if _os.getenv("VLLM_ASCEND_SKIP_TEXTGR_NZ", "0") == "1":
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        if not self._textgr_enabled or self._textgr_up is None:
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        down, up = self._merged_textgr_down(), self._textgr_up
        if (
            any(
                weight.dtype != torch.bfloat16 or weight.device.type != "npu" or weight.ndim != 2
                for weight in (down, up)
            )
            or down.shape[0] == 0
            or down.shape[1] == 0
            or down.shape[1] % 16 != 0
            or any(dim == 0 or dim % 16 != 0 for dim in up.shape)
            or not _textgr_decomposed_nz_supported()
        ):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        import torch_npu

        pad_rows = (16 - (down.shape[0] % 16)) % 16
        # Combined TextGR down weights have shape [hc_lowrank + hc_count, C*H]
        # (e.g., [260, 8192] for Qwen4Exp). Zero-pad trailing rows to a 16-row
        # FRACTAL_NZ boundary; _textgr_decomposed_mix only slices [:lowrank]
        # and [lowrank : lowrank + hc_count].
        down_aligned = F.pad(down, (0, 0, 0, pad_rows)).contiguous() if pad_rows else down.contiguous()
        try:
            nz_down = torch_npu.npu_format_cast(down_aligned, ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        # Preserve captured graph addresses when weights are reloaded.
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        return True

    def _can_use_textgr_nz_dispatch(self, hidden_states: torch.Tensor) -> bool:
        aclgraph_ok = (
            getattr(self, "_hc_decomposed_aclgraph", False)
            and getattr(self, "_hc_decomposed_max_rows", _HC_DECOMPOSED_MAX_ROWS) > 0
        )
        prefill_ok = getattr(self, "_hc_decomposed_prefill_min_rows", 0) > 0
        return (
            (aclgraph_ok or prefill_ok)
            and self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
        )

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        max_rows = getattr(self, "_hc_decomposed_max_rows", _HC_DECOMPOSED_MAX_ROWS)
        return (
            self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and 0 < hidden_states.shape[0] <= max_rows
            and hidden_states.stride(-1) == 1
            and _hc_decomposed_scope_active()
        )

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self._textgr_up
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_use_textgr_nz_dispatch(hidden_states):
            mixed, injection = torch.ops.vllm.qwen4_exp_textgr_nz_mix_dispatch(
                hidden_states,
                self._textgr_gamma,
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                float(self.config.rms_norm_eps),
                int(self.config.hc_lowrank),
                int(self.hc_count),
                bool(self.use_combine),
                int(getattr(self, "_hc_decomposed_max_rows", _HC_DECOMPOSED_MAX_ROWS)),
            )
            return hidden_states, mixed, (injection if self.use_combine else None)
        if self._can_mix_textgr_nz(hidden_states):
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self.use_combine:
            merged = down.weight.detach()
            w_down = merged[: self.config.hc_lowrank]
            w_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count]
        else:
            w_down = down.weight.detach()
            w_gate = None
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if self._can_use_textgr_nz_dispatch(hidden_states):
            combined, mixed, injection = torch.ops.vllm.qwen4_exp_textgr_nz_combine_mix_dispatch(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                float(self.config.rms_norm_eps),
                int(self.config.hc_lowrank),
                int(self.hc_count),
                bool(self.use_combine),
                int(getattr(self, "_hc_decomposed_max_rows", _HC_DECOMPOSED_MAX_ROWS)),
            )
            return combined, mixed, (injection if self.use_combine else None)
        # Fused norm consumes a full row of block output for every residual row.
        # Graph padding can leave fewer live block rows; combine_final handles
        # that case with masked loads, followed by the existing mix path.
        if self._can_mix_textgr_nz(hidden_states) and prev_block_output.shape[0] == hidden_states.shape[0]:
            combine_args = (
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, normalized = _hc_combine_final_norm_segmented(*combine_args)
            else:
                combined, normalized = _hc_combine_final_norm(*combine_args)
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


_TEXTGR_AUTOCALIB_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096)
_TEXTGR_AUTOCALIB_WARMUP_ITERS = 1
_TEXTGR_AUTOCALIB_MEASURE_ITERS = 3
_TEXTGR_AUTOCALIB_MIN_SPEEDUP_MARGIN = 0.03
_TEXTGR_AUTOCALIB_BUDGET_MS = 100.0
# Loose wall-clock hard ceiling guarding against a hung/deadlocked device sweep.
# The primary truncation budget is cumulative device Event time (budget_ms), which
# is immune to host CPU contention during multi-process concurrent cold start;
# wall_timeout_ms only catches genuine hangs, not slow-but-progressing hosts.
_TEXTGR_AUTOCALIB_WALL_TIMEOUT_MS = 2000.0
_TEXTGR_AUTOCALIB_ATTEMPTED: set[tuple[str, int, int, int, bool, object]] = set()


def _reset_textgr_autocalib_state() -> None:
    """Clear process-local startup auto-calibration state (for unit tests)."""
    _TEXTGR_AUTOCALIB_ATTEMPTED.clear()
    set_calibrated_hc_prefill_min_rows(None)


def _select_stable_crossover(
    bucket_timings: Sequence[tuple[int, float, float]],
    *,
    min_speedup_margin: float = _TEXTGR_AUTOCALIB_MIN_SPEEDUP_MARGIN,
) -> int:
    """Return the smallest R* where decomposed stably beats stock for all probed R >= R*.

    Each entry in ``bucket_timings`` is ``(rows, stock_ms, decomp_ms)``.
    Returns ``0`` when decomposed does not stably win on the tail of the sweep.
    """
    if not bucket_timings:
        return 0
    ordered = sorted(bucket_timings, key=lambda item: item[0])
    factor = 1.0 - float(min_speedup_margin)
    wins = [
        (stock_ms > 0.0 and decomp_ms > 0.0 and decomp_ms < stock_ms * factor)
        for _rows, stock_ms, decomp_ms in ordered
    ]
    if not wins[-1]:
        return 0
    idx = len(wins) - 1
    while idx > 0 and wins[idx - 1]:
        idx -= 1
    return int(ordered[idx][0])


def _time_npu_op_pair(
    event_cls,
    stock_fn,
    decomp_fn,
    *,
    warmup_iters: int = _TEXTGR_AUTOCALIB_WARMUP_ITERS,
    measure_iters: int = _TEXTGR_AUTOCALIB_MEASURE_ITERS,
) -> tuple[float, float, float]:
    """Measure median NPU execution latency (ms) of stock vs decomposed via Event.

    Returns ``(stock_ms, decomp_ms, total_device_ms)`` where ``total_device_ms`` is
    the cumulative device Event time consumed by the timed sweep (sum of all
    measured stock + decomposed iterations). Callers accumulate this across
    buckets to enforce a device-time budget that is immune to host CPU contention.
    """
    for _ in range(max(0, warmup_iters)):
        stock_fn()
        decomp_fn()
    stock_pairs = []
    decomp_pairs = []
    last_event = None
    for _ in range(max(1, measure_iters)):
        s_start = event_cls(enable_timing=True)
        s_end = event_cls(enable_timing=True)
        s_start.record()
        stock_fn()
        s_end.record()
        stock_pairs.append((s_start, s_end))
        d_start = event_cls(enable_timing=True)
        d_end = event_cls(enable_timing=True)
        d_start.record()
        decomp_fn()
        d_end.record()
        decomp_pairs.append((d_start, d_end))
        last_event = d_end
    if last_event is not None:
        sync_ev = getattr(last_event, "synchronize", None)
        if callable(sync_ev):
            sync_ev()
        else:
            npu_mod = getattr(torch, "npu", None)
            sync_npu = getattr(npu_mod, "synchronize", None)
            if callable(sync_npu):
                sync_npu()
    stock_ms = float(median(s.elapsed_time(e) for s, e in stock_pairs))
    decomp_ms = float(median(s.elapsed_time(e) for s, e in decomp_pairs))
    total_device_ms = float(
        sum(s.elapsed_time(e) for s, e in stock_pairs)
        + sum(s.elapsed_time(e) for s, e in decomp_pairs)
    )
    return stock_ms, decomp_ms, total_device_ms


def calibrate_textgr_prefill_threshold(
    module: AscendTextGatedResidual,
    *,
    buckets: Sequence[int] = _TEXTGR_AUTOCALIB_BUCKETS,
    warmup_iters: int = _TEXTGR_AUTOCALIB_WARMUP_ITERS,
    measure_iters: int = _TEXTGR_AUTOCALIB_MEASURE_ITERS,
    min_speedup_margin: float = _TEXTGR_AUTOCALIB_MIN_SPEEDUP_MARGIN,
    budget_ms: float = _TEXTGR_AUTOCALIB_BUDGET_MS,
    wall_timeout_ms: float = _TEXTGR_AUTOCALIB_WALL_TIMEOUT_MS,
) -> int | None:
    """Auto-calibrate eager prefill TextGR crossover R* (~<=100ms) using torch.npu.Event.

    The sweep is truncated by cumulative **device Event time** (``budget_ms``),
    not wall-clock time, so multi-process concurrent cold start cannot false-kill
    calibration via host CPU contention (device work may be ~20ms while the host
    wall-clock stretches past 100ms). A loose ``wall_timeout_ms`` hard ceiling
    still guards against a genuinely hung/deadlocked device sweep.

    Returns the calibrated threshold (``0`` if stock wins across the tail) or
    ``None`` on ineligibility/error/truncation so callers safely fall back to the
    static HardwareProfile default.
    """
    static_default = hc_decomposed_prefill_static_default()
    if _in_aclgraph_capture_or_warmup() or torch.compiler.is_compiling():
        return None
    gamma = getattr(module, "_textgr_gamma", None)
    nz_down = getattr(module, "_textgr_nz_down", None)
    nz_up = getattr(module, "_textgr_nz_up", None)
    nd_up = getattr(module, "_textgr_up", None)
    if (
        not getattr(module, "_textgr_enabled", False)
        or gamma is None
        or nz_down is None
        or nz_up is None
        or nd_up is None
        or getattr(gamma.device, "type", None) != "npu"
    ):
        return None
    event_cls = getattr(getattr(torch, "npu", None), "Event", None)
    if not callable(event_cls):
        logger.warning_once(
            "TextGR prefill auto-calibration skipped (torch.npu.Event unavailable); "
            "falling back to HardwareProfile static default (%d).",
            static_default,
        )
        return None
    ordered_buckets = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if not ordered_buckets:
        return None

    hidden_buf: torch.Tensor | None = None
    try:
        nd_down = module._merged_textgr_down()
        eps = float(module.config.rms_norm_eps)
        lowrank = int(module.config.hc_lowrank)
        hc_count = int(module.hc_count)
        use_combine = bool(module.use_combine)
        timings: list[tuple[int, float, float]] = []
        truncated = False
        with torch.inference_mode():
            hidden_buf = torch.full(
                (ordered_buckets[-1], int(module.hyper_hidden_size)),
                0.05,
                dtype=torch.bfloat16,
                device=gamma.device,
            )
            if not can_use_hc_persistent_norm(hidden_buf, gamma, hc_count):
                logger.warning_once(
                    "TextGR prefill auto-calibration skipped (persistent norm ineligible for shape); "
                    "falling back to HardwareProfile static default (%d).",
                    static_default,
                )
                return None
            # One-shot JIT/workspace warmup on the smallest bucket before starting
            # the timed sweep budget so cold Triton compilation does not truncate
            # measurements of larger buckets.
            if warmup_iters > 0:
                x0 = hidden_buf[: ordered_buckets[0]]
                _run_stock_textgr_mix(x0, gamma, nd_down, nd_up, eps, lowrank, hc_count, use_combine)
                _run_decomposed_persistent_textgr_mix(x0, gamma, nz_down, nz_up, eps, lowrank, hc_count, use_combine)
                sync_npu = getattr(getattr(torch, "npu", None), "synchronize", None)
                if callable(sync_npu):
                    sync_npu()
            t0 = time.monotonic()
            device_elapsed_ms = 0.0
            for idx, rows in enumerate(ordered_buckets):
                # Primary budget: cumulative device Event time, immune to host CPU
                # contention during multi-process concurrent cold start.
                if idx > 0 and device_elapsed_ms >= budget_ms:
                    truncated = True
                    break
                # Loose wall-clock hard ceiling: catches genuine hangs/deadlocks only.
                if (time.monotonic() - t0) * 1000.0 >= wall_timeout_ms:
                    truncated = True
                    break
                x = hidden_buf[:rows]
                stock_ms, decomp_ms, bucket_device_ms = _time_npu_op_pair(
                    event_cls,
                    lambda x=x: _run_stock_textgr_mix(x, gamma, nd_down, nd_up, eps, lowrank, hc_count, use_combine),
                    lambda x=x: _run_decomposed_persistent_textgr_mix(
                        x, gamma, nz_down, nz_up, eps, lowrank, hc_count, use_combine
                    ),
                    warmup_iters=0 if idx == 0 else warmup_iters,
                    measure_iters=measure_iters,
                )
                device_elapsed_ms += bucket_device_ms
                timings.append((rows, stock_ms, decomp_ms))
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if truncated:
            logger.warning_once(
                "TextGR prefill auto-calibration truncated before finishing sweep "
                "(device Event %.1f ms vs budget %.1f ms; wall %.1f ms vs timeout %.1f ms); "
                "falling back to HardwareProfile static default (%d).",
                device_elapsed_ms,
                budget_ms,
                elapsed_ms,
                wall_timeout_ms,
                static_default,
            )
            return None
        r_star = _select_stable_crossover(timings, min_speedup_margin=min_speedup_margin)
        summary = ", ".join(f"R={r}:stock={s:.3f}ms/decomp={d:.3f}ms" for r, s, d in timings)
        logger.info(
            "TextGR prefill auto-calibration selected R*=%d in %.1f ms wall / %.1f ms device (%s)",
            r_star,
            elapsed_ms,
            device_elapsed_ms,
            summary,
        )
        return r_star
    except Exception as exc:
        logger.warning_once(
            "TextGR prefill auto-calibration failed (%s); falling back to HardwareProfile static default (%d).",
            exc,
            static_default,
        )
        return None
    finally:
        del hidden_buf


def _maybe_autocalibrate_textgr_prefill(prepared_modules: Sequence[AscendTextGatedResidual]) -> int:
    """Run one-shot startup TextGR prefill R* calibration and refresh module thresholds."""
    if not prepared_modules:
        return hc_decomposed_prefill_min_rows()
    if not hc_decomposed_prefill_autocalib_enabled():
        return hc_decomposed_prefill_min_rows()
    probe = next((m for m in prepared_modules if getattr(m, "use_combine", False)), prepared_modules[0])
    gamma = getattr(probe, "_textgr_gamma", None)
    if gamma is None:
        return hc_decomposed_prefill_min_rows()
    sig = (
        str(gamma.device),
        int(probe.hyper_hidden_size),
        int(probe.config.hc_lowrank),
        int(probe.hc_count),
        bool(probe.use_combine),
        gamma.dtype,
    )
    if sig not in _TEXTGR_AUTOCALIB_ATTEMPTED:
        _TEXTGR_AUTOCALIB_ATTEMPTED.add(sig)
        calibrated = calibrate_textgr_prefill_threshold(probe)
        if calibrated is not None:
            set_calibrated_hc_prefill_min_rows(calibrated)
    resolved = hc_decomposed_prefill_min_rows()
    for module in prepared_modules:
        module._hc_decomposed_prefill_min_rows = resolved
    return resolved


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    prepared_modules: list[AscendTextGatedResidual] = []
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_textgr_nz_weights():
                nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
                if nz_down is None or nz_up is None:
                    raise RuntimeError("TextGR NZ preparation succeeded without both weights")
                nz_modules += 1
                nz_bytes += sum(weight.untyped_storage().nbytes() for weight in (nz_down, nz_up))
                prepared_modules.append(module)
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)
        calibrator = globals().get("_maybe_autocalibrate_textgr_prefill")
        if callable(calibrator):
            calibrator(prepared_modules)
