# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

import torch

from vllm_ascend.models.qwen4_exp.opt_config import gdn_prefill_fused_qkv_norm
from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_qkv_l2norm import (
    can_use_fused_gdn_prefill_qkv_l2norm,
)


def test_gdn_prefill_fused_qkv_norm_flag_defaults_off() -> None:
    assert gdn_prefill_fused_qkv_norm({}) is False
    assert gdn_prefill_fused_qkv_norm({"VLLM_ASCEND_GDN_PREFILL_FUSED_QKV_NORM": "0"}) is False
    assert gdn_prefill_fused_qkv_norm({"VLLM_ASCEND_GDN_PREFILL_FUSED_QKV_NORM": "1"}) is True


def test_can_use_fused_gdn_prefill_qkv_l2norm_cpu_fail_closed() -> None:
    q = torch.empty((1, 8, 16, 128), dtype=torch.bfloat16)
    k = torch.empty((1, 8, 16, 128), dtype=torch.bfloat16)
    v = torch.empty((1, 8, 32, 128), dtype=torch.bfloat16)
    assert can_use_fused_gdn_prefill_qkv_l2norm(q, k, v) is False
