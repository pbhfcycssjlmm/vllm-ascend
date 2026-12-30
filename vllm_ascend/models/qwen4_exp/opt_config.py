# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unified opt-in feature registry for Qwen4-35B-A3B on Atlas A3 and Atlas A5.

Every optimization in this registry is strictly opt-in (default OFF) so Stock
behavior and ``torch_compile_cache`` hashes remain 100% unchanged when no
opt-in flag is set. Canonical ``VLLM_ASCEND_*`` environment variables take
precedence while preserving transparent backward-compatible aliases for
existing launch commands.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

FeatureKind = Literal["bool", "int", "str", "cli"]
FeatureDomain = Literal["kernels", "speculative_mtp", "tiered_kv_offload", "elastic_pd_lifecycle"]

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
DEFAULT_HC_DECOMPOSED_MAX_ROWS = 256


@dataclass(frozen=True)
class OptFeatureSpec:
    """Metadata describing a single opt-in Qwen4-35B-A3B optimization."""

    key: str
    domain: FeatureDomain
    canonical_env: str
    aliases: tuple[str, ...] = ()
    kind: FeatureKind = "bool"
    default: bool | int | str = False
    affects_compile: bool = False
    description: str = ""


FEATURE_REGISTRY: dict[str, OptFeatureSpec] = {
    "gdn_prefill_vfirst_false": OptFeatureSpec(
        key="gdn_prefill_vfirst_false",
        domain="kernels",
        canonical_env="VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE",
        aliases=("O27F_GDN_PREFILL_VFIRST_FALSE",),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Boundary-only transpose with state_v_first=False for FLA GDN prefill.",
    ),
    "gdn_prefill_fused_qkv_norm": OptFeatureSpec(
        key="gdn_prefill_fused_qkv_norm",
        domain="kernels",
        canonical_env="VLLM_ASCEND_GDN_PREFILL_FUSED_QKV_NORM",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Fused persistent Triton Q/K/V transpose + L2-norm for fused CANN GDN prefill.",
    ),
    "moe_shared_routed_quant_reuse": OptFeatureSpec(
        key="moe_shared_routed_quant_reuse",
        domain="kernels",
        canonical_env="VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Reuse a single dynamic INT8 activation quantization across routed and "
            "A8_INT_FUSED shared experts in local AllGather MoE layers (eliminates "
            "duplicate per-layer quant and halves init_routing input bandwidth)."
        ),
    ),
    "ple_prepack_conv_weight": OptFeatureSpec(
        key="ple_prepack_conv_weight",
        domain="kernels",
        canonical_env="VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Cache tap-major [K, C] dtype-matched PLE short-conv weights across "
            "steps (refill_derived + version-guarded) to eliminate per-layer "
            "Transpose/Cast kernels."
        ),
    ),
    "ple_aicore_argsort": OptFeatureSpec(
        key="ple_aicore_argsort",
        domain="kernels",
        canonical_env="VLLM_ASCEND_PLE_AICORE_ARGSORT",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Cast NPU integer/bool stable argsort keys to float32 inside "
            "PleShortConvAttentionMetadataBuilder.build so ArgSort dispatches "
            "on AiCore instead of falling back to AiCPU."
        ),
    ),
    "static_kernel_freeze": OptFeatureSpec(
        key="static_kernel_freeze",
        domain="kernels",
        canonical_env="VLLM_ASCEND_STATIC_KERNEL_FREEZE",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Extend StaticKernel variable-length op blacklist (GDN/UnionSparseGen) "
            "and freeze AclGraph.run_eagerly_compile post-capture to prevent runtime "
            "static kernel recompilation stalls."
        ),
    ),
    "qsa_union_zero_d2h": OptFeatureSpec(
        key="qsa_union_zero_d2h",
        domain="kernels",
        canonical_env="VLLM_ASCEND_QSA_UNION_ZERO_D2H",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Avoid synchronous D2H seq_lens copy in QSA Union prefill by reading "
            "CPU seq_lens_cpu_upper_bound and staging via a 4-slot pinned host "
            "ring buffer with non-blocking H2D."
        ),
    ),
    "greedy_sampler_fastpath": OptFeatureSpec(
        key="greedy_sampler_fastpath",
        domain="kernels",
        canonical_env="VLLM_ASCEND_GREEDY_SAMPLER_FASTPATH",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description=(
            "Bit-exact zero-D2H-sync greedy argmax fastpath for MRV2 Sampler and "
            "single-launch Triton greedy RejectionSampler verification."
        ),
    ),
    "qsa_presplit_mrope": OptFeatureSpec(
        key="qsa_presplit_mrope",
        domain="kernels",
        canonical_env="VLLM_ASCEND_QSA_PRESPLIT_MROPE",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=True,
        description=(
            "Pre-split contiguous cos/sin MRoPE buffers once per step in "
            "Qwen4ExpPreparedInputAdapter to eliminate per-layer chunk+contiguous."
        ),
    ),
    "qsa_metadata_triton": OptFeatureSpec(
        key="qsa_metadata_triton",
        domain="kernels",
        canonical_env="VLLM_ASCEND_QSA_META_TRITON",
        aliases=("O28_QSA_META_TRITON",),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Ascend-native Triton QSA metadata preparation.",
    ),
    "hc_decomposed_max_rows": OptFeatureSpec(
        key="hc_decomposed_max_rows",
        domain="kernels",
        canonical_env="VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS",
        aliases=(),
        kind="int",
        default=0,
        affects_compile=True,
        description="Dynamic TextGR FRACTAL_NZ decomposed Triton max-row threshold (e.g. 1024 on A5).",
    ),
    "hc_decomposed_aclgraph": OptFeatureSpec(
        key="hc_decomposed_aclgraph",
        domain="kernels",
        canonical_env="VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH",
        aliases=("O36_HC_DECOMPOSED_ACLGRAPH",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Runtime custom-op dispatch for TextGR FRACTAL_NZ under torch.compile + ACLGraph.",
    ),
    "hc_decomposed_persistent": OptFeatureSpec(
        key="hc_decomposed_persistent",
        domain="kernels",
        canonical_env="VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Persistent contiguous-slice Triton-Ascend kernels for TextGR (N >= 16).",
    ),
    "hc_decomposed_prefill_min_rows": OptFeatureSpec(
        key="hc_decomposed_prefill_min_rows",
        domain="kernels",
        canonical_env="VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS",
        aliases=(),
        kind="int",
        default=0,
        affects_compile=True,
        description=(
            "Eager prefill TextGR decomposed threshold: explicit int override, 'auto' "
            "(startup ~100ms Event calibration), or 'static' (HardwareProfile default)."
        ),
    ),
    "mtp_buf_outside_compile": OptFeatureSpec(
        key="mtp_buf_outside_compile",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE",
        aliases=("O27E_MTP_BUF_OUTSIDE_COMPILE",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Defer MTP multi-hidden slice copy outside torch.compile.",
    ),
    "mtp_w8a8_lm_head": OptFeatureSpec(
        key="mtp_w8a8_lm_head",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_MTP_W8A8_LM_HEAD",
        aliases=("O30A_MTP_LMHEAD_W8A8_NZ",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Lossless draft-only W8A8 FRACTAL_NZ MTP lm_head (target BF16 verifier untouched).",
    ),
    "mtp_w8a8_moe": OptFeatureSpec(
        key="mtp_w8a8_moe",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_MTP_W8A8_MOE",
        aliases=("O30B_MTP_MOE_W8A8_NZ",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Lossless draft-only W8A8 FRACTAL_NZ MTP routed MoE experts.",
    ),
    "prefill_mtp_attn_only": OptFeatureSpec(
        key="prefill_mtp_attn_only",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY",
        aliases=("O31_PREFILL_MTP_ATTN_ONLY",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Pure kv_producer MTP attention-only early exit and dead MLP weight pruning.",
    ),
    "prefill_mtp_kv_only": OptFeatureSpec(
        key="prefill_mtp_kv_only",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_PREFILL_MTP_KV_ONLY",
        aliases=("O31_V2_KV_ONLY",),
        kind="bool",
        default=False,
        affects_compile=True,
        description="Extend pure kv_producer MTP pruning to skip QSA top-k/attention and o_proj.",
    ),
    "mtp_trunc_vocab_map": OptFeatureSpec(
        key="mtp_trunc_vocab_map",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_MTP_TRUNC_VOCAB_MAP",
        aliases=("O34_MTP_TRUNC_VOCAB_MAP",),
        kind="str",
        default="",
        affects_compile=True,
        description="Path to domain-calibrated 256-aligned truncated draft vocab map JSON.",
    ),
    "dynamic_mtp": OptFeatureSpec(
        key="dynamic_mtp",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_DYNAMIC_MTP",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description="MRV2 batch/multimodal/acceptance-adaptive dynamic MTP depth controller (k=1/2->0).",
    ),
    "dynamic_mtp_config": OptFeatureSpec(
        key="dynamic_mtp_config",
        domain="speculative_mtp",
        canonical_env="VLLM_ASCEND_DYNAMIC_MTP_CONFIG",
        aliases=(),
        kind="str",
        default="",
        affects_compile=False,
        description="JSON/KV policy overrides for MRV2 dynamic MTP (schedule, hysteresis, ViT/MM/accept guards).",
    ),
    "hybrid_l2_offload": OptFeatureSpec(
        key="hybrid_l2_offload",
        domain="tiered_kv_offload",
        canonical_env="CLI:--kv-transfer-config OffloadingConnector",
        aliases=(),
        kind="cli",
        default=False,
        affects_compile=False,
        description="3-in-1 hybrid QSA+GDN coalesced 1-DMA native Host DRAM L2 KV offload.",
    ),
    "pinned_slab_pack": OptFeatureSpec(
        key="pinned_slab_pack",
        domain="tiered_kv_offload",
        canonical_env="VLLM_ASCEND_PINNED_SLAB_PACK",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Binary pow2 FFD pinned slab packing (primary: kv_connector_extra_config.pack_pinned_slabs).",
    ),
    "mamba_offload_replay_align": OptFeatureSpec(
        key="mamba_offload_replay_align",
        domain="tiered_kv_offload",
        canonical_env="VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Align Turn-1 Mamba offload replay boundary when blocks_per_chunk > 1.",
    ),
    "mooncake_kv_both": OptFeatureSpec(
        key="mooncake_kv_both",
        domain="elastic_pd_lifecycle",
        canonical_env="VLLM_ASCEND_MOONCAKE_KV_BOTH",
        aliases=("O35_MOONCAKE_KV_BOTH",),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Elastic kv_role=kv_both support on MooncakePullConnector.",
    ),
    "level1_nz_sleep": OptFeatureSpec(
        key="level1_nz_sleep",
        domain="elastic_pd_lifecycle",
        canonical_env="VLLM_ASCEND_LEVEL1_NZ_SLEEP",
        aliases=("GLC_LEVEL1_NZ_SLEEP_ENABLE",),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Fail-Before-Release pure-inference level=1 FRACTAL_NZ sleep/wake.",
    ),
    "force_fa3": OptFeatureSpec(
        key="force_fa3",
        domain="elastic_pd_lifecycle",
        canonical_env="VLLM_ASCEND_FORCE_FA3",
        aliases=(),
        kind="bool",
        default=False,
        affects_compile=False,
        description="Opt-in dense GQA flash_attn_npu_3 selector override.",
    ),
}



def _raw_env_value(
    canonical: str,
    aliases: tuple[str, ...] = (),
    env: Mapping[str, str] | None = None,
) -> str | None:
    source = os.environ if env is None else env
    if canonical in source:
        return source[canonical]
    for alias in aliases:
        if alias in source:
            return source[alias]
    return None


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def _parse_nonneg_int(raw: str | None, default: int = 0) -> int:
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        return default
    try:
        value = int(stripped)
    except ValueError:
        return default
    return max(value, 0)


def get_feature_value(key: str, env: Mapping[str, str] | None = None) -> bool | int | str:
    """Resolve the current value of a registered opt-in feature."""
    spec = FEATURE_REGISTRY[key]
    if spec.kind == "cli":
        return False
    raw = _raw_env_value(spec.canonical_env, spec.aliases, env=env)
    if spec.kind == "bool":
        return _parse_bool(raw, default=bool(spec.default))
    if spec.kind == "int":
        return _parse_nonneg_int(raw, default=int(spec.default))
    if raw is None:
        return str(spec.default)
    return raw.strip()


def is_enabled(key: str, env: Mapping[str, str] | None = None) -> bool:
    """Return True when a registered feature is explicitly enabled."""
    val = get_feature_value(key, env=env)
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val > 0
    return bool(val)


def gdn_prefill_vfirst_false(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("gdn_prefill_vfirst_false", env=env))


def gdn_prefill_fused_qkv_norm(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("gdn_prefill_fused_qkv_norm", env=env))


def moe_shared_routed_quant_reuse(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("moe_shared_routed_quant_reuse", env=env))


def ple_prepack_conv_weight(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("ple_prepack_conv_weight", env=env))


def ple_aicore_argsort(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("ple_aicore_argsort", env=env))


def static_kernel_freeze(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("static_kernel_freeze", env=env))


def qsa_union_zero_d2h(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("qsa_union_zero_d2h", env=env))


def greedy_sampler_fastpath(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("greedy_sampler_fastpath", env=env))


def qsa_presplit_mrope(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("qsa_presplit_mrope", env=env))


def qsa_metadata_triton(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("qsa_metadata_triton", env=env))


def hc_decomposed_max_rows(env: Mapping[str, str] | None = None) -> int:
    """Effective TextGR FRACTAL_NZ row threshold (defaults to stock 256 when unset)."""
    spec = FEATURE_REGISTRY["hc_decomposed_max_rows"]
    raw = _raw_env_value(spec.canonical_env, spec.aliases, env=env)
    if raw is not None:
        return _parse_nonneg_int(raw, default=DEFAULT_HC_DECOMPOSED_MAX_ROWS)
    return DEFAULT_HC_DECOMPOSED_MAX_ROWS


def hc_decomposed_aclgraph(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("hc_decomposed_aclgraph", env=env))


def hc_decomposed_persistent(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("hc_decomposed_persistent", env=env))


_CALIBRATED_HC_PREFILL_MIN_ROWS: int | None = None
_AUTOCALIB_KEYWORDS = frozenset({"auto"})
_STATIC_PROFILE_KEYWORDS = frozenset({"static", "profile"})


def get_calibrated_hc_prefill_min_rows() -> int | None:
    """Return startup auto-calibrated TextGR prefill R*, or None if not calibrated."""
    return _CALIBRATED_HC_PREFILL_MIN_ROWS


def set_calibrated_hc_prefill_min_rows(threshold: int | None) -> None:
    """Record (or clear when None) the startup auto-calibrated TextGR prefill R*."""
    global _CALIBRATED_HC_PREFILL_MIN_ROWS
    _CALIBRATED_HC_PREFILL_MIN_ROWS = None if threshold is None else max(0, int(threshold))


def hc_decomposed_prefill_static_default() -> int:
    """Resolve static HardwareProfile default for persistent TextGR prefill R*."""
    try:
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        profile = get_current_hardware_profile()
        if not profile.supports(HardwareCapability.QWEN4EXP_HC_PERSISTENT_KERNELS):
            return 0
        threshold = profile.qwen4exp_hc_persistent_prefill_min_rows
        return max(0, int(threshold)) if threshold is not None else 0
    except Exception:
        return 0


def hc_decomposed_prefill_autocalib_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when startup ~100ms TextGR prefill R* auto-calibration should run.

    Strictly opt-in (default OFF on Stock): requires ``VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1``
    and no explicit numeric or ``static``/``profile`` override in
    ``VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS``.
    """
    if not hc_decomposed_persistent(env=env):
        return False
    spec = FEATURE_REGISTRY["hc_decomposed_prefill_min_rows"]
    raw = _raw_env_value(spec.canonical_env, spec.aliases, env=env)
    if raw is not None:
        token = raw.strip().lower()
        if token in _AUTOCALIB_KEYWORDS:
            return True
        if token in _STATIC_PROFILE_KEYWORDS or token:
            return False
    try:
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        return bool(get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_HC_PERSISTENT_KERNELS))
    except Exception:
        return False


def hc_decomposed_prefill_min_rows(env: Mapping[str, str] | None = None) -> int:
    """Resolve eager prefill TextGR threshold with 3-tier precedence:

    1. Explicit numeric env override (``VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS=<int>``)
    2. Startup auto-calibrated ``R*`` (when ``VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1``)
    3. ``HardwareProfile.qwen4exp_hc_persistent_prefill_min_rows`` static default
    """
    spec = FEATURE_REGISTRY["hc_decomposed_prefill_min_rows"]
    raw = _raw_env_value(spec.canonical_env, spec.aliases, env=env)
    use_static_only = False
    if raw is not None:
        token = raw.strip().lower()
        if token in _AUTOCALIB_KEYWORDS:
            pass
        elif token in _STATIC_PROFILE_KEYWORDS:
            use_static_only = True
        elif token:
            return _parse_nonneg_int(token, default=0)
    if not hc_decomposed_persistent(env=env):
        return 0
    if not use_static_only and _CALIBRATED_HC_PREFILL_MIN_ROWS is not None:
        return _CALIBRATED_HC_PREFILL_MIN_ROWS
    return hc_decomposed_prefill_static_default()


def hc_decomposed_enabled(env: Mapping[str, str] | None = None) -> bool:
    return hc_decomposed_max_rows(env=env) > 0


def hc_decomposed_force_small_batch(env: Mapping[str, str] | None = None) -> bool:
    raw = _raw_env_value(
        "VLLM_ASCEND_HC_DECOMPOSED_FORCE_SMALL_BATCH",
        ("O36_HC_DECOMPOSED_FORCE_SMALL_BATCH",),
        env=env,
    )
    return _parse_bool(raw, default=False)


def mtp_buf_outside_compile(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("mtp_buf_outside_compile", env=env))


def mtp_trunc_vocab_map(env: Mapping[str, str] | None = None) -> str:
    return str(get_feature_value("mtp_trunc_vocab_map", env=env))


def dynamic_mtp_enabled(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("dynamic_mtp", env=env))


def dynamic_mtp_config_str(env: Mapping[str, str] | None = None) -> str:
    return str(get_feature_value("dynamic_mtp_config", env=env))


def mtp_w8a8_lm_head(env: Mapping[str, str] | None = None) -> bool:
    """Draft-only W8A8 FRACTAL_NZ lm_head (yields automatically to truncated vocab map)."""
    if mtp_trunc_vocab_map(env=env):
        return False
    return bool(get_feature_value("mtp_w8a8_lm_head", env=env))


def mtp_w8a8_moe(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("mtp_w8a8_moe", env=env))


def prefill_mtp_attn_only(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("prefill_mtp_attn_only", env=env))


def prefill_mtp_kv_only(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("prefill_mtp_kv_only", env=env))


def prefill_mtp_allow_non_producer(env: Mapping[str, str] | None = None) -> bool:
    raw = _raw_env_value(
        "VLLM_ASCEND_PREFILL_MTP_ALLOW_NON_PRODUCER",
        ("O31_ALLOW_NON_PRODUCER",),
        env=env,
    )
    return _parse_bool(raw, default=False)


def pinned_slab_pack_env(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("pinned_slab_pack", env=env))


def mamba_offload_replay_align(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("mamba_offload_replay_align", env=env))


def mooncake_kv_both(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("mooncake_kv_both", env=env))


def level1_nz_sleep(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("level1_nz_sleep", env=env))


def force_fa3(env: Mapping[str, str] | None = None) -> bool:
    return bool(get_feature_value("force_fa3", env=env))


def active_compile_factors(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return active graph-affecting opt-in flags for torch_compile_cache isolation.

    Returns an empty dict when all opt-in flags are OFF so Stock compile cache
    hashes remain 100% untouched across both Atlas A3 and Atlas A5.
    """
    factors: dict[str, str] = {}
    for key, spec in FEATURE_REGISTRY.items():
        if not spec.affects_compile:
            continue
        val = get_feature_value(key, env=env)
        if spec.kind == "bool" and val:
            factors[key] = "1"
        elif spec.kind == "int" and isinstance(val, int) and val > 0:
            factors[key] = str(val)
        elif spec.kind == "str" and isinstance(val, str) and val:
            factors[key] = val
    return factors
