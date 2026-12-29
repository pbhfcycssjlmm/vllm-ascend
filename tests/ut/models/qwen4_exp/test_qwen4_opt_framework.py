# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU pure-stdlib unit tests for the unified Qwen4 opt-in framework."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import py_compile
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[4]
OPT_CONFIG_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "opt_config.py"
MANIFEST_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "FEATURE_LIFECYCLE.json"
MTP_OPT_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "mtp_opt.py"
CPU_NPU_PATH = (
    REPO_ROOT
    / "vllm_ascend"
    / "distributed"
    / "kv_transfer"
    / "kv_pool"
    / "kv_offload"
    / "native"
    / "cpu_npu.py"
)
SHARED_EXPERTS_PATH = REPO_ROOT / "vllm_ascend" / "ops" / "fused_moe" / "shared_experts.py"
MAMBA_ALIGN_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "worker" / "patch_mamba_offload_align.py"


def _load_module_direct(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_opt_config_in_sys_modules():
    """Register lightweight parent package stubs so leaf modules import without torch/vllm."""
    for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.qwen4_exp"):
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(REPO_ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = stub
    return _load_module_direct("vllm_ascend.models.qwen4_exp.opt_config", OPT_CONFIG_PATH)


def _extract_functions_from_file(path: Path, func_names: tuple[str, ...]) -> dict[str, object]:
    """Compile and evaluate selected pure-Python top-level functions from a file without side effects."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    wanted = set(func_names)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {n.name for n in selected} == wanted, f"Missing functions in {path}: {wanted - {n.name for n in selected}}"
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(sub_mod)
    namespace: dict[str, object] = {}
    exec(compile(sub_mod, str(path), "exec"), namespace)
    return namespace


class TestQwen4OptRegistryAndLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.opt = _ensure_opt_config_in_sys_modules()
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_all_flags_default_off_and_compile_factors_empty(self) -> None:
        empty_env: dict[str, str] = {}
        for key in self.opt.FEATURE_REGISTRY:
            self.assertFalse(
                self.opt.is_enabled(key, env=empty_env),
                f"Feature {key!r} must default to OFF when env is empty",
            )
        self.assertEqual(self.opt.active_compile_factors(env=empty_env), {})
        self.assertEqual(self.opt.hc_decomposed_max_rows(env=empty_env), 256)
        self.assertFalse(self.opt.hc_decomposed_aclgraph(env=empty_env))

    def test_canonical_and_legacy_aliases_and_precedence(self) -> None:
        # Legacy aliases turn features ON cleanly.
        self.assertTrue(self.opt.gdn_prefill_vfirst_false({"O27F_GDN_PREFILL_VFIRST_FALSE": "1"}))
        self.assertTrue(self.opt.qsa_metadata_triton({"O28_QSA_META_TRITON": "1"}))
        self.assertTrue(self.opt.mtp_buf_outside_compile({"O27E_MTP_BUF_OUTSIDE_COMPILE": "1"}))
        self.assertTrue(self.opt.mtp_w8a8_lm_head({"O30A_MTP_LMHEAD_W8A8_NZ": "1"}))
        self.assertTrue(self.opt.mtp_w8a8_moe({"O30B_MTP_MOE_W8A8_NZ": "1"}))
        self.assertTrue(self.opt.prefill_mtp_attn_only({"O31_PREFILL_MTP_ATTN_ONLY": "1"}))
        self.assertTrue(self.opt.prefill_mtp_kv_only({"O31_V2_KV_ONLY": "1"}))
        self.assertEqual(
            self.opt.mtp_trunc_vocab_map({"O34_MTP_TRUNC_VOCAB_MAP": " /tmp/vmap.json "}),
            "/tmp/vmap.json",
        )
        self.assertTrue(self.opt.mooncake_kv_both({"O35_MOONCAKE_KV_BOTH": "1"}))
        self.assertTrue(self.opt.hc_decomposed_aclgraph({"O36_HC_DECOMPOSED_ACLGRAPH": "1"}))
        self.assertTrue(self.opt.level1_nz_sleep({"GLC_LEVEL1_NZ_SLEEP_ENABLE": "1"}))
        self.assertTrue(self.opt.force_fa3({"VLLM_ASCEND_FORCE_FA3": "1"}))
        self.assertTrue(self.opt.pinned_slab_pack_env({"VLLM_ASCEND_PINNED_SLAB_PACK": "1"}))
        self.assertTrue(self.opt.mamba_offload_replay_align({"VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN": "1"}))

        # Canonical flag overrides legacy alias even when explicitly set to "0".
        self.assertFalse(
            self.opt.hc_decomposed_aclgraph(
                {"VLLM_ASCEND_HC_DECOMPOSED_ACLGRAPH": "0", "O36_HC_DECOMPOSED_ACLGRAPH": "1"}
            )
        )
        # O30A yields automatically when O34 truncated vocab map is active.
        self.assertFalse(
            self.opt.mtp_w8a8_lm_head(
                {"VLLM_ASCEND_MTP_W8A8_LM_HEAD": "1", "VLLM_ASCEND_MTP_TRUNC_VOCAB_MAP": "/tmp/vmap.json"}
            )
        )

    def test_hc_decomposed_threshold_resolution(self) -> None:
        self.assertEqual(self.opt.hc_decomposed_max_rows({}), 256)

    def test_envs_py_registers_all_canonical_lifecycle_flags(self) -> None:
        envs_src = (REPO_ROOT / "vllm_ascend" / "envs.py").read_text(encoding="utf-8")
        feats = self.manifest.get("features", {})
        items = feats.values() if isinstance(feats, dict) else feats
        for feat in items:
            canonical = feat.get("canonical_env") or ""
            if canonical.startswith("VLLM_ASCEND_"):
                self.assertIn(
                    f'"{canonical}"',
                    envs_src,
                    f"Canonical flag {canonical} from FEATURE_LIFECYCLE.json missing in vllm_ascend/envs.py",
                )
        self.assertEqual(self.opt.hc_decomposed_max_rows({"O36_HC_DECOMPOSED_ACLGRAPH": "1"}), 256)
        self.assertEqual(self.opt.hc_decomposed_max_rows({"VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS": "1024"}), 1024)
        self.assertEqual(
            self.opt.hc_decomposed_max_rows(
                {"O36_HC_DECOMPOSED_ACLGRAPH": "1", "VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS": "0"}
            ),
            0,
        )

    def test_compile_factors_populated_cleanly(self) -> None:
        factors = self.opt.active_compile_factors(
            {
                "VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE": "1",  # runtime-only (not compile)
                "O36_HC_DECOMPOSED_ACLGRAPH": "1",
                "VLLM_ASCEND_HC_DECOMPOSED_MAX_ROWS": "1024",
                "O34_MTP_TRUNC_VOCAB_MAP": "/data/vocab.json",
                "O35_MOONCAKE_KV_BOTH": "1",  # runtime-only (not compile)
            }
        )
        self.assertEqual(
            factors,
            {
                "hc_decomposed_aclgraph": "1",
                "hc_decomposed_max_rows": "1024",
                "mtp_trunc_vocab_map": "/data/vocab.json",
            },
        )

    def test_lifecycle_manifest_1to1_parity_with_registry(self) -> None:
        manifest_features = self.manifest["features"]
        registry_keys = set(self.opt.FEATURE_REGISTRY.keys())
        manifest_keys = set(manifest_features.keys())
        self.assertEqual(
            manifest_keys,
            registry_keys,
            f"Manifest/registry drift: extra={manifest_keys - registry_keys}, missing={registry_keys - manifest_keys}",
        )
        for key, spec in self.opt.FEATURE_REGISTRY.items():
            entry = manifest_features[key]
            self.assertEqual(entry["domain"], spec.domain, f"Domain mismatch for {key}")
            self.assertEqual(entry["canonical_env"], spec.canonical_env, f"canonical_env mismatch for {key}")
            self.assertEqual(tuple(entry["legacy_aliases"]), spec.aliases, f"aliases mismatch for {key}")
            for req_field in ("serving_value", "upstream_pr", "upstream_replacement", "sunset_condition", "status"):
                self.assertTrue(entry.get(req_field), f"Missing {req_field} for {key}")
        # Verify closed #26666 was replaced with upstream vllm#76705.
        self.assertEqual(manifest_features["prefill_mtp_attn_only"]["upstream_pr"], "vllm-project/vllm#76705")
        self.assertEqual(manifest_features["prefill_mtp_kv_only"]["upstream_pr"], "vllm-project/vllm#76705")
        self.assertNotIn("26666", json.dumps(self.manifest))


class TestPinnedSlabPackingMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ns = _extract_functions_from_file(CPU_NPU_PATH, ("_next_pow2", "_plan_pinned_slab_layout"))
        cls.next_pow2 = staticmethod(ns["_next_pow2"])
        cls.plan_slabs = staticmethod(ns["_plan_pinned_slab_layout"])

    def test_next_pow2_edges(self) -> None:
        self.assertEqual(self.next_pow2(0), 1)
        self.assertEqual(self.next_pow2(1), 1)
        self.assertEqual(self.next_pow2(2), 2)
        self.assertEqual(self.next_pow2(3), 4)
        self.assertEqual(self.next_pow2(256), 256)
        self.assertEqual(self.next_pow2(257), 512)

    def test_empty_and_zero_sized_shapes(self) -> None:
        self.assertEqual(self.plan_slabs([]), [])
        zero_slabs = self.plan_slabs([(0, 128), (4, 0)])
        self.assertEqual(len(zero_slabs), 1)
        self.assertEqual(zero_slabs[0][0], 0)
        self.assertEqual({it[4] for it in zero_slabs[0][1]}, {0, 1})

    def test_exact_pow2_total_stays_single_slab(self) -> None:
        # Four 512B tensors sum to exactly 2048B (exact pow2) -> must NOT split into 2 slabs.
        slabs = self.plan_slabs([(2, 256)] * 4, align=256)
        self.assertEqual(len(slabs), 1)
        self.assertEqual(slabs[0][0], 2048)

    def test_hybrid_qsa_gdn_slab_packing_savings_and_alignment(self) -> None:
        # Realistic 41-tensor hybrid profile where each tensor exceeds a power of two.
        shapes = [(1024, 1100)] * 20 + [(1024, 560)] * 16 + [(1024, 150)] * 5
        slabs = self.plan_slabs(shapes, align=256)
        seen_indices: set[int] = set()
        total_slab_pow2 = 0
        for slab_bytes, bucket in slabs:
            total_slab_pow2 += self.next_pow2(slab_bytes)
            off = 0
            for aligned, nbytes, rows, cols, idx in bucket:
                self.assertEqual(off % 256, 0)
                self.assertEqual(nbytes, rows * cols)
                self.assertGreaterEqual(aligned, nbytes)
                self.assertEqual(aligned % 256, 0)
                self.assertNotIn(idx, seen_indices)
                seen_indices.add(idx)
                off += aligned
            self.assertEqual(off, slab_bytes)
        self.assertEqual(seen_indices, set(range(len(shapes))))
        unpacked_pow2 = sum(self.next_pow2(r * c) for r, c in shapes)
        self.assertLess(len(slabs), len(shapes))
        self.assertLess(total_slab_pow2, unpacked_pow2 * 0.70)


class TestPrefillMtpPruningRoleGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_opt_config_in_sys_modules()
        cls.mtp_opt = _load_module_direct("vllm_ascend.models.qwen4_exp.mtp_opt", MTP_OPT_PATH)

    def test_role_guard_allows_only_pure_kv_producer(self) -> None:
        producer = SimpleNamespace(is_kv_producer=True, is_kv_consumer=False, kv_role="kv_producer")
        consumer = SimpleNamespace(is_kv_producer=False, is_kv_consumer=True, kv_role="kv_consumer")
        both = SimpleNamespace(is_kv_producer=True, is_kv_consumer=True, kv_role="kv_both")
        neither = SimpleNamespace(is_kv_producer=False, is_kv_consumer=False, kv_role="none")

        self.assertEqual(self.mtp_opt.check_prefill_mtp_role_allowed(producer), (True, "pure_kv_producer"))
        self.assertFalse(self.mtp_opt.check_prefill_mtp_role_allowed(consumer)[0])
        self.assertFalse(self.mtp_opt.check_prefill_mtp_role_allowed(both)[0])
        self.assertFalse(self.mtp_opt.check_prefill_mtp_role_allowed(neither)[0])
        self.assertTrue(self.mtp_opt.check_prefill_mtp_role_allowed(consumer, allow_non_producer=True)[0])

    def test_is_active_respects_env_and_refuses_consumer(self) -> None:
        producer = SimpleNamespace(is_kv_producer=True, is_kv_consumer=False, kv_role="kv_producer")
        consumer = SimpleNamespace(is_kv_producer=False, is_kv_consumer=True, kv_role="kv_consumer")
        both = SimpleNamespace(is_kv_producer=True, is_kv_consumer=True, kv_role="kv_both")

        # Default OFF even on kv_producer
        self.assertFalse(self.mtp_opt.is_prefill_mtp_attn_only_active({}, kv_transfer_config=producer))
        # Enabled ON -> allowed on kv_producer, hard-refused on kv_consumer and kv_both
        env_on = {"VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY": "1"}
        self.assertTrue(self.mtp_opt.is_prefill_mtp_attn_only_active(env_on, kv_transfer_config=producer))
        self.assertFalse(self.mtp_opt.is_prefill_mtp_attn_only_active(env_on, kv_transfer_config=consumer))
        self.assertFalse(self.mtp_opt.is_prefill_mtp_attn_only_active(env_on, kv_transfer_config=both))
        # Legacy alias works identically
        self.assertTrue(
            self.mtp_opt.is_prefill_mtp_attn_only_active({"O31_PREFILL_MTP_ATTN_ONLY": "1"}, kv_transfer_config=producer)
        )


class TestValidateConsistencyDtypeTolerance(unittest.TestCase):
    def _run_validate_with_dtype(self, dtype_name: str, allclose_result: bool = True) -> dict[str, object]:
        source = SHARED_EXPERTS_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(SHARED_EXPERTS_PATH))
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSharedExperts"
        )
        method_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "validate_consistency"
        )
        mod = ast.Module(body=[method_node], type_ignores=[])
        ast.fix_missing_locations(mod)

        recorded: dict[str, object] = {}

        class _FakeTensor:
            def __mul__(self, _other):
                return self

            def __sub__(self, _other):
                return self

            def abs(self):
                return self

            def max(self):
                return self

            def sum(self):
                return self

            def norm(self):
                return self

            def item(self):
                return 0.0

        fake_torch = SimpleNamespace(
            bfloat16="bfloat16",
            float16="float16",
            float32="float32",
            rand=lambda *_a, **_kw: _FakeTensor(),
            allclose=lambda a, b, **kw: recorded.update(kw) or allclose_result,
        )
        fake_path_enum = SimpleNamespace(W8A8_MXFP_LINEAR="W8A8_MXFP_LINEAR", LINEAR_WRAPPER="LINEAR_WRAPPER")
        ns: dict[str, object] = {
            "torch": fake_torch,
            "SharedExpertMLPPath": fake_path_enum,
            "logger": SimpleNamespace(error=MagicMock(), info_once=MagicMock()),
        }
        exec(compile(mod, str(SHARED_EXPERTS_PATH), "exec"), ns)
        validate_fn = ns["validate_consistency"]
        dummy_self = SimpleNamespace(
            shared_expert_input_size=16,
            in_dtype=getattr(fake_torch, dtype_name),
            layer=lambda x: x,
            part1=lambda x: x,
            _select_mlp_path=lambda: fake_path_enum.LINEAR_WRAPPER,
            apply_activation=lambda x: x,
            part2=lambda x, y: x,
        )
        validate_fn(dummy_self)
        return recorded

    def test_bf16_fp16_fp32_tolerances(self) -> None:
        self.assertEqual(self._run_validate_with_dtype("bfloat16"), {"rtol": 1e-2, "atol": 1e-2})
        self.assertEqual(self._run_validate_with_dtype("float16"), {"rtol": 1e-3, "atol": 1e-3})
        self.assertEqual(self._run_validate_with_dtype("float32"), {"rtol": 1e-5, "atol": 1e-8})

    def test_mismatch_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self._run_validate_with_dtype("bfloat16", allclose_result=False)


class TestMambaOffloadReplayAlign(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_opt_config_in_sys_modules()
        cls.mod = _load_module_direct("vllm_ascend.patch.worker.patch_mamba_offload_align", MAMBA_ALIGN_PATH)

    def test_align_boundary_opt_in_and_math(self) -> None:
        recorded: list[tuple[object, int, int]] = []
        sched = SimpleNamespace(
            _mamba_align_size=2560,
            config=SimpleNamespace(blocks_per_chunk=4),
            access_mode=SimpleNamespace(can_write=True),
            _maybe_register_shared_prefix_junction=lambda st, b, h: recorded.append((st, b, h)),
        )
        req_status = SimpleNamespace(req=SimpleNamespace(num_prompt_tokens=26732, shared_prefix_boundary=0))
        # Default OFF -> no-op
        self.assertIsNone(self.mod.align_mamba_offload_replay_boundary(sched, req_status, 0, env={}))
        self.assertEqual(recorded, [])
        # Enabled ON -> pins round_down(26731, 2560) = 25600
        env_on = {"VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN": "1"}
        self.assertEqual(self.mod.align_mamba_offload_replay_boundary(sched, req_status, 0, env=env_on), 25600)
        self.assertEqual(recorded, [(req_status, 25600, 0)])

    def test_patch_wraps_scheduler_idempotently(self) -> None:
        calls: list[tuple[int, int]] = []

        class _DummyScheduler:
            def __init__(self) -> None:
                self._mamba_align_size = 2560
                self.config = SimpleNamespace(blocks_per_chunk=4)
                self.access_mode = SimpleNamespace(can_write=True)

            def _maybe_register_shared_prefix_junction(self, _st, boundary: int, hit: int) -> None:
                calls.append((boundary, hit))

            def _complete_lookup(self, req_status):
                if getattr(req_status, "full_hit", None) is not None:
                    self._maybe_register_shared_prefix_junction(req_status, req_status.full_hit, 0)
                return 0

        self.assertTrue(self.mod.apply_mamba_offload_align_patch(_DummyScheduler))
        self.assertTrue(self.mod.apply_mamba_offload_align_patch(_DummyScheduler))
        s = _DummyScheduler()
        st = SimpleNamespace(req=SimpleNamespace(num_prompt_tokens=26732, shared_prefix_boundary=0))
        with patch.dict("os.environ", {"VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN": "1"}, clear=False):
            self.assertEqual(s._complete_lookup(st), 0)
        self.assertEqual(calls, [(25600, 0)])

    def test_patch_fallback_wraps_get_num_new_matched_tokens(self) -> None:
        calls: list[tuple[int, int]] = []

        class _FallbackScheduler:
            def __init__(self) -> None:
                self._mamba_align_size = 2560
                self.config = SimpleNamespace(blocks_per_chunk=4)
                self.access_mode = SimpleNamespace(can_write=True)
                self._req_status: dict[str, object] = {}

            def _maybe_register_shared_prefix_junction(self, _st, boundary: int, hit: int) -> None:
                calls.append((boundary, hit))

            def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
                self._req_status[request.request_id] = SimpleNamespace(req=request)
                return 0, False

        self.assertTrue(self.mod.apply_mamba_offload_align_patch(_FallbackScheduler))
        s = _FallbackScheduler()
        req = SimpleNamespace(request_id="r1", num_prompt_tokens=26732, shared_prefix_boundary=0)
        with patch.dict("os.environ", {"VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN": "1"}, clear=False):
            self.assertEqual(s.get_num_new_matched_tokens(req, 0), (0, False))
        self.assertEqual(calls, [(25600, 0)])


class TestTouchedFilesSyntaxAndHygiene(unittest.TestCase):
    TOUCHED_PY_FILES = (
        "vllm_ascend/models/qwen4_exp/opt_config.py",
        "vllm_ascend/compilation/compiler_interface.py",
        "vllm_ascend/ops/fused_moe/fused_moe.py",
        "vllm_ascend/ops/fused_moe/shared_experts.py",
        "vllm_ascend/ops/fused_moe/routed_experts.py",
        "vllm_ascend/ops/triton_ple.py",
        "vllm_ascend/models/qwen4_exp/ple.py",
        "vllm_ascend/device/device_op.py",
        "vllm_ascend/ops/triton/qwen4_exp/qsa_meta.py",
        "vllm_ascend/models/qwen4_exp/hc_fused.py",
        "vllm_ascend/models/qwen4_exp/mtp_opt.py",
        "vllm_ascend/models/qwen4_exp/model.py",
        "vllm_ascend/models/qwen4_exp/mtp.py",
        "vllm_ascend/models/qwen4_exp/qsa.py",
        "vllm_ascend/models/qwen4_exp/lightning_indexer.py",
        "vllm_ascend/attention/gdn.py",
        "vllm_ascend/attention/gdn_attn_builder.py",
        "vllm_ascend/ops/gdn_checkpoint.py",
        "vllm_ascend/ops/fused_moe/routed_experts.py",
        "vllm_ascend/worker/v2/spec_decode/mtp/speculator.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/npu.py",
        "vllm_ascend/patch/worker/patch_mamba_offload_align.py",
        "vllm_ascend/patch/platform/__init__.py",
        "vllm_ascend/patch/worker/__init__.py",
        "vllm_ascend/patch/__init__.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py",
        "vllm_ascend/attention/backend_selector.py",
        "vllm_ascend/worker/worker.py",
        "vllm_ascend/platform.py",
        "vllm_ascend/envs.py",
        "tests/ut/models/qwen4_exp/test_qwen4_opt_framework.py",
        "tests/ut/models/qwen4_exp/test_qwen4_fusion_port.py",
    )

    def test_py_compile_all_touched_python_files(self) -> None:
        import re
        import shutil
        import subprocess
        import tempfile

        py310_re = re.compile(
            r"^\s*(?:match\s+.+:|case\s+.+:|except\*\s+|type\s+[A-Za-z_]\w*\s*=|with\s*\()"
        )
        py310_exe: str | None = None
        if sys.version_info < (3, 10):
            for name in ("python3.13", "python3.12", "python3.11", "python3.10"):
                cand = shutil.which(name)
                if cand:
                    chk = subprocess.run(
                        [cand, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"],
                        capture_output=True,
                        check=False,
                    )
                    if chk.returncode == 0:
                        py310_exe = cand
                        break

        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, rel_path in enumerate(self.TOUCHED_PY_FILES):
                full_path = REPO_ROOT / rel_path
                self.assertTrue(full_path.exists(), f"Missing touched file: {rel_path}")
                cfile = str(Path(tmpdir) / f"f_{idx}.pyc")
                try:
                    py_compile.compile(str(full_path), cfile=cfile, doraise=True)
                except py_compile.PyCompileError as exc:
                    if sys.version_info >= (3, 10):
                        raise
                    if py310_exe is not None:
                        res = subprocess.run(
                            [
                                py310_exe,
                                "-c",
                                "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
                                str(full_path),
                                cfile,
                            ],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(res.returncode, 0, f"Py3.10+ compile failed for {rel_path}: {res.stderr}")
                        continue
                    src_lines = full_path.read_text(encoding="utf-8").splitlines()
                    m_line = re.search(r"\bline\s+(\d+)\b", str(exc))
                    lineno = int(m_line.group(1)) if m_line else None
                    window = (
                        src_lines[max(0, lineno - 2) : min(len(src_lines), lineno + 1)]
                        if lineno is not None and 1 <= lineno <= len(src_lines)
                        else []
                    )
                    if not any(py310_re.search(ln) for ln in window + str(exc).splitlines()):
                        raise

    def test_no_legacy_monkey_patch_folders_exist(self) -> None:
        self.assertFalse((REPO_ROOT / "qwen4_a5_opt").exists(), "Legacy qwen4_a5_opt/ must be removed")
        self.assertFalse((REPO_ROOT / "qwen4_a3_opt").exists(), "Legacy qwen4_a3_opt/ must be removed")

    def test_custom_op_modules_bind_torch_at_module_scope(self) -> None:
        """Any module registering direct_register_custom_op with annotations must import torch at module scope."""
        for rel_path in (
            "vllm_ascend/models/qwen4_exp/mtp_opt.py",
            "vllm_ascend/models/qwen4_exp/hc_fused.py",
        ):
            src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(src)
            has_top_torch = False
            for node in tree.body:
                if isinstance(node, ast.Import) and any(a.name == "torch" for a in node.names):
                    has_top_torch = True
                elif isinstance(node, ast.Try):
                    for sub in node.body:
                        if isinstance(sub, ast.Import) and any(a.name == "torch" for a in sub.names):
                            has_top_torch = True
            self.assertTrue(has_top_torch, f"{rel_path} must bind torch at module scope for custom_op infer_schema")


class TestGdnVfirstHardwareProfileAndQsaMetaGuard(unittest.TestCase):
    def test_gdn_vfirst_false_gated_by_hardware_profile_capability(self) -> None:
        _ensure_opt_config_in_sys_modules()
        hw_src = (REPO_ROOT / "vllm_ascend" / "device" / "hardware_profile.py").read_text(encoding="utf-8")
        # HardwareCapability declares FLA_GDN_PREFILL_BOUNDARY_TRANSPOSE exclusively on A5.
        self.assertIn("FLA_GDN_PREFILL_BOUNDARY_TRANSPOSE = auto()", hw_src)
        self.assertEqual(hw_src.count("HardwareCapability.FLA_GDN_PREFILL_BOUNDARY_TRANSPOSE"), 1)

        dev_op_path = REPO_ROOT / "vllm_ascend" / "device" / "device_op.py"
        dev_op_src = dev_op_path.read_text(encoding="utf-8")
        # Enforce zero runtime device -> models layer inversion in _should_use_gdn_state_v_first.
        self.assertNotIn("vllm_ascend.models.qwen4_exp", dev_op_src)
        tree = ast.parse(dev_op_src, filename=str(dev_op_path))
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_should_use_gdn_state_v_first"
        )
        sub_mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        cap_sentinel = object()
        fake_cap_enum = SimpleNamespace(FLA_GDN_PREFILL_BOUNDARY_TRANSPOSE=cap_sentinel)
        supported = {"flag": False}

        class _FakeProfile:
            def supports(self, cap) -> bool:
                return cap is cap_sentinel and supported["flag"]

        ns: dict[str, object] = {
            "HardwareCapability": fake_cap_enum,
            "get_current_hardware_profile": lambda: _FakeProfile(),
        }
        exec(compile(sub_mod, str(dev_op_path), "exec"), ns)
        fn = ns["_should_use_gdn_state_v_first"]
        cu = [0, 512]
        chunks = list(range(16))
        with patch.dict("os.environ", {"VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE": "1"}, clear=False):
            # A3 / unsupported profile MUST keep Stock state_v_first=True even when env=1.
            supported["flag"] = False
            self.assertTrue(fn(cu, chunks))
            # A5 / supported profile enables state_v_first=False when crossover triggers.
            supported["flag"] = True
            self.assertFalse(fn(cu, chunks))
        with patch.dict("os.environ", {"VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE": "0"}, clear=False):
            supported["flag"] = True
            self.assertTrue(fn(cu, chunks))
        # Legacy alias remains backward-compatible when canonical env is absent.
        with patch.dict("os.environ", {"O27F_GDN_PREFILL_VFIRST_FALSE": "1"}, clear=False):
            os_env_bak = sys.modules["os"].environ.pop("VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE", None)
            try:
                supported["flag"] = True
                self.assertFalse(fn(cu, chunks))
            finally:
                if os_env_bak is not None:
                    sys.modules["os"].environ["VLLM_ASCEND_GDN_PREFILL_VFIRST_FALSE"] = os_env_bak

    def test_qsa_meta_dummy_padding_bounds_guard_stdlib(self) -> None:
        qsa_path = REPO_ROOT / "vllm_ascend" / "ops" / "triton" / "qwen4_exp" / "qsa_meta.py"
        tree = ast.parse(qsa_path.read_text(encoding="utf-8"), filename=str(qsa_path))
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_qsa_metadata_npu_triton"
        )
        sub_mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        class _Vec:
            def __init__(self, data: list[int], cols: int = 0) -> None:
                self._data = list(data)
                self.shape = (len(data), cols) if cols else (len(data),)
                self.device = "npu"

            def numel(self) -> int:
                return len(self._data)

            def stride(self, dim: int) -> int:
                return self.shape[1] if dim == 0 and len(self.shape) > 1 else 1

            def __getitem__(self, item):
                if isinstance(item, slice):
                    return _VecSlice(self._data, item)
                return self._data[item]

        class _VecSlice:
            def __init__(self, backing: list[int], sl: slice) -> None:
                self._backing = backing
                self._indices = list(range(*sl.indices(len(backing))))
                self.shape = (len(self._indices),)

            def __getitem__(self, item):
                if isinstance(item, slice):
                    sub = self._indices[item]
                    return _VecSlice(self._backing, slice(sub[0], sub[-1] + 1) if sub else slice(0, 0))
                return self._backing[self._indices[item]]

            def zero_(self) -> None:
                for i in self._indices:
                    self._backing[i] = 0

            def fill_(self, val: int) -> None:
                for i in self._indices:
                    self._backing[i] = val

            def tolist(self) -> list[int]:
                return [self._backing[i] for i in self._indices]

        class _StubKernel:
            def __getitem__(self, _grid):
                return lambda *_a, **_kw: None

        import math as _math

        ns: dict[str, object] = {
            "_LOGGED_HIT": True,
            "math": _math,
            "_qsa_token_meta_kernel": _StubKernel(),
            "_qsa_work_ends_kernel": _StubKernel(),
            "_qsa_work_meta_kernel": _StubKernel(),
            "logger": SimpleNamespace(info=MagicMock()),
        }
        exec(compile(sub_mod, str(qsa_path), "exec"), ns)
        build_fn = ns["build_qsa_metadata_npu_triton"]

        def _run(live_val: int):
            t2r = _Vec([1, 2, 3, 4])
            lpos = _Vec([10, 11, 12, 13])
            vblk = _Vec([0, 0, 0, 0])
            smap = _Vec([0, 0, 0, 0])
            meta = SimpleNamespace(
                num_actual_tokens=4,
                num_reqs=3,
                query_start_loc=_Vec([0, 1, 2, 4]),
                query_start_loc_cpu=_Vec([0, live_val]),
                seq_lens=_Vec([1, 1, 2]),
                slot_mapping=smap,
                block_table_tensor=_Vec([0, 0, 0], cols=2),
            )
            out_t2r, out_lpos, _, _ = build_fn(meta, t2r, lpos, vblk, smap, storage_block_size=16, compress_ratio=1)
            return out_t2r.tolist(), out_lpos.tolist()

        self.assertEqual(_run(2), ([1, 2, 0, 0], [10, 11, -1, -1]))
        self.assertEqual(_run(-1), ([1, 2, 3, 4], [10, 11, 12, 13]))
        self.assertEqual(_run(4), ([1, 2, 3, 4], [10, 11, 12, 13]))
        self.assertEqual(_run(9), ([1, 2, 3, 4], [10, 11, 12, 13]))


if __name__ == "__main__":
    unittest.main()
