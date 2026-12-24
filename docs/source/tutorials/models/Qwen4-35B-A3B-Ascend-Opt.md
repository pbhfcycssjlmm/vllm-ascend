# Qwen4-35B-A3B Unified Optimization Guide (Atlas A3 & Atlas A5)

This guide covers deploying **Qwen4-35B-A3B** on both **Ascend Atlas A3 (910C)** and
**Ascend Atlas A5 (950DT)** from a **single unified branch (`feat/qwen4-35b-a3b`)**.
Following upstream `vllm-ascend` architecture, all hardware-generation differences are
governed strictly by [`HardwareProfile`](../../../vllm_ascend/device/hardware_profile.py)
(`HardwareCapability` + typed policy/threshold fields) and `get_vectorcore_num()` for
persistent Triton grid sizing — never by split hardware branches or ad-hoc SoC string checks.

All optimizations are **strictly opt-in (default OFF)**, governed by a single feature
registry ([`opt_config.py`](../../../vllm_ascend/models/qwen4_exp/opt_config.py)) and
lifecycle manifest ([`FEATURE_LIFECYCLE.json`](../../../vllm_ascend/models/qwen4_exp/FEATURE_LIFECYCLE.json)).
When no opt-in flags are set, execution and `torch_compile_cache` hashes remain 100%
identical to Stock `vllm-ascend`.

## 1. One-Command Deployment (A3 & A5)

Install directly in editable mode inside your Ascend container — no post-install
patch scripts required:

```bash
pip install --no-deps -e .
```

When any graph-affecting opt-in flag is enabled, `AscendCompiler.compile_factors()`
automatically isolates `torch_compile_cache` entries on both Atlas A3 and Atlas A5.

## 2. Four-Domain Optimization Matrix

| Domain | Capability | Canonical Flag (`VLLM_ASCEND_*`) | Legacy Alias | Default | Targets |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1 · Kernels** | FLA GDN prefill `state_v_first=False` | `VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1` | `O27F_GDN_PREFILL_VFIRST_FALSE` | OFF | A3, A5 |
| **1 · Kernels** | ~~Triton fused decode `shared_expert_gate` (`M<=128`)~~ (**DEPRECATED**: `-20.5 pt` MME scalar-sigmoid drift; superseded by vector `moe_gate_add` `#28188`) | `VLLM_ASCEND_FUSED_SHARED_GATE=1` | `O29A_FUSED_SHARED_GATE` | **DO NOT USE** | Retired |
| **1 · Kernels** | Ascend-Triton QSA metadata builder | `VLLM_ASCEND_QSA_META_TRITON=1` | `O28_QSA_META_TRITON` | OFF | A3, A5 |
| **1 · Kernels** | Dynamic TextGR FRACTAL_NZ max-row threshold | `VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS=<N>` | — | `256` (stock) | A3, A5 |
| **1 · Kernels** | Runtime custom-op TextGR NZ dispatch (ACLGraph) | `VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1` | `O36_HC_DECOMPOSED_ACLGRAPH` | OFF | A3, A5 |
| **2 · Speculative MTP** | Defer MTP hidden-buffer copy outside compile | `VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE=1` | `O27E_MTP_BUF_OUTSIDE_COMPILE` | OFF | A3, A5 |
| **2 · Speculative MTP** | Lossless draft-only W8A8 FRACTAL_NZ `lm_head` | `VLLM_ASCEND_MTP_W8A8_LM_HEAD=1` | `O30A_MTP_LMHEAD_W8A8_NZ` | OFF | A3, A5 |
| **2 · Speculative MTP** | Lossless draft-only W8A8 FRACTAL_NZ routed MoE | `VLLM_ASCEND_MTP_W8A8_MOE=1` | `O30B_MTP_MOE_W8A8_NZ` | OFF | A3 (`npugraph_ex=False`) |
| **2 · Speculative MTP** | Pure `kv_producer` MTP attention-only early exit | `VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1` | `O31_PREFILL_MTP_ATTN_ONLY` | OFF | A3, A5 (Prefill only) |
| **2 · Speculative MTP** | Pure `kv_producer` MTP KV-only QSA & `o_proj` skip | `VLLM_ASCEND_PREFILL_MTP_KV_ONLY=1` | `O31_V2_KV_ONLY` | OFF | A3, A5 (Prefill only) |
| **2 · Speculative MTP** | Calibrated truncated draft vocab W8A8 local argmax | `VLLM_ASCEND_MTP_TRUNC_VOCAB_MAP=<json>` | `O34_MTP_TRUNC_VOCAB_MAP` | OFF | A3, A5 |
| **3 · Tiered KV Offload** | 3-in-1 hybrid QSA+GDN coalesced 1-DMA L2 offload | `--kv-transfer-config OffloadingConnector` | — | CLI opt-in | A3, A5 |
| **3 · Tiered KV Offload** | Binary pow2 FFD pinned slab packing | `kv_connector_extra_config.pack_pinned_slabs: true` | `VLLM_ASCEND_PINNED_SLAB_PACK=1` | OFF | A3, A5 |
| **3 · Tiered KV Offload** | Turn-1 Mamba boundary alignment (`bpc > 1`) | `VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1` | — | OFF | A3, A5 |
| **4 · Elastic PD & Lifecycle** | MooncakePullConnector elastic `kv_role=kv_both` | `VLLM_ASCEND_MOONCAKE_KV_BOTH=1` | `O35_MOONCAKE_KV_BOTH` | OFF | A3, A5 |
| **4 · Elastic PD & Lifecycle** | Fail-Before-Release FRACTAL_NZ `level=1` sleep/wake | `VLLM_ASCEND_LEVEL1_NZ_SLEEP=1` | `GLC_LEVEL1_NZ_SLEEP_ENABLE` | OFF | A3, A5 |
| **4 · Elastic PD & Lifecycle** | Dense GQA `flash_attn_npu_3` selector override | `VLLM_ASCEND_FORCE_FA3=1` | — | OFF | A3 eval |

## 3. Recommended Production Opt-In Profiles

### 3.1 Atlas A5 (Ascend 950DT, 96 GiB HBM/Die)

Recommended topology: **`5P+3D`** PD disaggregation (`DEVICE_URMA` + `RouteServer V6` + `--scheduling-policy priority`) for mixed commercial traffic (`92.8%–95.6%` SLA). Do **not** pass `--pid=host` on shared hosts.

```bash
export OMP_NUM_THREADS=4
export GBSA_PAGE_SIZE=128
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=1024
export ACLNN_CACHE_LIMIT=2048
export MALLOC_ARENA_MAX=4
export MALLOC_TRIM_THRESHOLD_=131072
export VLLM_KV_CACHE_LAYOUT=BLHNC

# Certified lossless A5 opt-in stack (6-arm 2,374-Q MME verified: 1,861/2,374 vs Stock 1,863/2,374, errors=0)
# Note: keep VLLM_ASCEND_FUSED_SHARED_GATE=0 (vector moe_gate_add from #28188 runs automatically).
export VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1
export VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS=1024
export VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT=1
export VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS=2048
export VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1
export VLLM_ASCEND_MTP_W8A8_LM_HEAD=1

# Pure kv_producer (Prefill-only) nodes may additionally enable:
# export VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1
# export VLLM_ASCEND_PREFILL_MTP_KV_ONLY=1
```

### 3.2 Atlas A3 (Ascend 910C, 64 GiB HBM/Die)

Recommended native graph stack (`enable_npugraph_ex=false`, `FULL_DECODE_ONLY` ACLGraph on Decode, `--enforce-eager` on Prefill):

```bash
export OMP_NUM_THREADS=4
export GBSA_PAGE_SIZE=128
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=1024
export ACLNN_CACHE_LIMIT=2048
export MALLOC_ARENA_MAX=4
export MALLOC_TRIM_THRESHOLD_=131072
export VLLM_KV_CACHE_LAYOUT=BLHNC

# Certified lossless A3 opt-in stack
export VLLM_ASCEND_MTP_BUF_OUTSIDE_COMPILE=1
export VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE=1
export VLLM_ASCEND_QSA_META_TRITON=1
export VLLM_ASCEND_MTP_W8A8_LM_HEAD=1
export VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH=1

# Optional capacity & elastic lifecycle flags:
# export VLLM_ASCEND_MTP_W8A8_MOE=1          # Only when enable_npugraph_ex=false
# export VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1 # Strictly pure kv_producer only (auto-refuses kv_consumer/kv_both)
# export VLLM_ASCEND_PREFILL_MTP_KV_ONLY=1
# export VLLM_ASCEND_LEVEL1_NZ_SLEEP=1       # Fail-Before-Release level=1 FRACTAL_NZ sleep/wake
# export VLLM_ASCEND_MOONCAKE_KV_BOTH=1      # Elastic Pull kv_role=kv_both
```

### 3.3 Tiered Host DRAM L2 KV Offloading (`blocks_per_chunk > 1`)

Pass `--kv-transfer-config` with `OffloadingConnector` and `NPUOffloadingSpec` (`pack_pinned_slabs: true`, aligned with `vllm-project/vllm-ascend#27820`):

```bash
export VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1
# --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"NPUOffloadingSpec","spec_module_path":"vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu","cpu_bytes_to_use":137438953472,"block_size":2560,"pack_pinned_slabs":true}}'
```

## 4. Prior Art & Attribution

This unified framework builds under Apache-2.0 on upstream `vllm-project/vllm` and
`vllm-project/vllm-ascend`, including prior art from:

- `vllm-project/vllm-ascend#26670` & `#27242` (TextGR FRACTAL_NZ decomposition & dynamic custom-op dispatch)
- `vllm-project/vllm-ascend#26755` (FLA GDN prefill `state_v_first=False`)
- `vllm-project/vllm-ascend#27404` (Model-neutral Triton fused shared-expert gate & BF16 consistency tolerances)
- `vllm-project/vllm#67908`, `#73162`, `#76705`, `vllm-project/vllm-ascend#21668`, `#26964`, `#27239` (Speculative MTP optimizations)
- `vllm-project/vllm-ascend#24611`, `#24366`, `#27820` & `vllm-project/vllm#58413` (Hybrid native L2 offload, pinned slab packing, and Mamba boundary alignment)
- `vllm-project/vllm-ascend#27719`, `#22572`, `#26538` (Elastic Mooncake Pull `kv_both` and FRACTAL_NZ sleep lifecycle)
