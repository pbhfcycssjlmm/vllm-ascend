# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU Python 3.9 unit tests for MRV2 batch/multimodal-adaptive dynamic MTP."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import py_compile
import re
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[4]
DYNAMIC_MTP_PATH = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "dynamic_mtp.py"
PATCH_DYNAMIC_MTP_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "platform" / "patch_dynamic_mtp.py"
OPT_CONFIG_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "opt_config.py"
COMPILER_INTERFACE_PATH = REPO_ROOT / "vllm_ascend" / "compilation" / "compiler_interface.py"
MAMBA_HYBRID_PATH = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "model_states" / "mamba_hybrid.py"
ACLGRAPH_PATH = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "aclgraph.py"
SPECULATOR_PATH = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "speculator.py"


def _ensure_stub_packages() -> None:
    pkgs = (
        "vllm_ascend",
        "vllm_ascend.worker",
        "vllm_ascend.worker.v2",
        "vllm_ascend.worker.v2.spec_decode",
        "vllm_ascend.patch",
        "vllm_ascend.patch.platform",
        "vllm_ascend.models",
        "vllm_ascend.models.qwen4_exp",
    )
    for pkg in pkgs:
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(REPO_ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = stub


def _load_direct(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestDynamicMTPConfigAndDefaultOff(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_stub_packages()
        cls.dm = _load_direct("vllm_ascend.worker.v2.spec_decode.dynamic_mtp", DYNAMIC_MTP_PATH)
        cls.opt = _load_direct("vllm_ascend.models.qwen4_exp.opt_config", OPT_CONFIG_PATH)

    def test_default_off_zero_behavior_change(self) -> None:
        cfg = self.dm.DynamicMTPConfig.from_env({})
        self.assertFalse(cfg.enabled)
        self.assertFalse(self.opt.dynamic_mtp_enabled({}))
        self.assertEqual(self.opt.dynamic_mtp_config_str({}), "")
        self.assertEqual(self.opt.active_compile_factors({"VLLM_ASCEND_DYNAMIC_MTP": "1"}), {})

    def test_json_and_kv_parsing_and_validation(self) -> None:
        env_json = {
            "VLLM_ASCEND_DYNAMIC_MTP": "1",
            "VLLM_ASCEND_DYNAMIC_MTP_CONFIG": json.dumps(
                {
                    "schedule": [[1, 32, 2], [33, 64, 1], [65, 128, 0]],
                    "hysteresis_reqs": 6,
                    "min_hold_steps": 3,
                    "max_scheduled_tokens_for_spec": 2048,
                    "mm_ratio_threshold": 0.4,
                    "min_accept_rate": 0.3,
                    "skip_draft_prefill_on_zero": True,
                }
            ),
        }
        cfg = self.dm.DynamicMTPConfig.from_env(env_json)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.schedule, ((1, 32, 2), (33, 64, 1), (65, 128, 0)))
        self.assertEqual(cfg.hysteresis_reqs, 6)
        self.assertEqual(cfg.min_hold_steps, 3)
        self.assertEqual(cfg.max_scheduled_tokens_for_spec, 2048)
        self.assertAlmostEqual(cfg.mm_ratio_threshold, 0.4)
        self.assertTrue(cfg.skip_draft_prefill_on_zero)

        env_kv = {
            "VLLM_ASCEND_DYNAMIC_MTP": "true",
            "VLLM_ASCEND_DYNAMIC_MTP_CONFIG": "hysteresis_reqs=2,min_hold_steps=5,disable_on_encoder_active=0",
        }
        cfg_kv = self.dm.DynamicMTPConfig.from_env(env_kv)
        self.assertEqual(cfg_kv.hysteresis_reqs, 2)
        self.assertEqual(cfg_kv.min_hold_steps, 5)
        self.assertFalse(cfg_kv.disable_on_encoder_active)

        with self.assertRaises(ValueError):
            self.dm.DynamicMTPConfig.from_env(
                {"VLLM_ASCEND_DYNAMIC_MTP": "1", "VLLM_ASCEND_DYNAMIC_MTP_CONFIG": '{"schedule": [[2, 16, 1]]}'}
            )
        with self.assertRaises(ValueError):
            self.dm.DynamicMTPConfig.from_env(
                {
                    "VLLM_ASCEND_DYNAMIC_MTP": "1",
                    "VLLM_ASCEND_DYNAMIC_MTP_CONFIG": '{"schedule": [[1, 16, 2], [16, 32, 1]]}',
                }
            )


class TestDynamicMTPStateMachine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_stub_packages()
        cls.dm = _load_direct("vllm_ascend.worker.v2.spec_decode.dynamic_mtp", DYNAMIC_MTP_PATH)

    def _make_controller(self, **overrides):
        params = dict(
            enabled=True,
            schedule=((1, 32, 2), (33, 64, 1), (65, 128, 0)),
            hysteresis_reqs=4,
            min_hold_steps=3,
            max_scheduled_tokens_for_spec=1024,
            disable_on_encoder_active=True,
            mm_ratio_threshold=0.5,
            mm_max_k=0,
            min_accept_rate=0.35,
            ema_decay=0.5,
            min_accept_samples=4,
            probe_interval_steps=4,
        )
        params.update(overrides)
        cfg = self.dm.DynamicMTPConfig(**params)
        return self.dm.DynamicMTPController(cfg, max_num_seqs=128, max_spec_tokens=2)

    def test_immediate_downgrade_and_hysteresis_hold_upgrade(self) -> None:
        ctrl = self._make_controller()
        self.assertEqual(ctrl.decide_step_k(num_reqs=16, total_scheduled_tokens=48).num_spec_tokens, 2)
        # Immediate downgrade across tier boundaries (32->33, 64->65).
        d1 = ctrl.decide_step_k(num_reqs=33, total_scheduled_tokens=99)
        self.assertEqual(d1.num_spec_tokens, 1)
        d2 = ctrl.decide_step_k(num_reqs=65, total_scheduled_tokens=130)
        self.assertEqual(d2.num_spec_tokens, 0)
        self.assertEqual(ctrl.downgrade_events, 2)

        # Hovering in deadband (61..64 > 64 - 4 = 60) must NOT thrash back to k=1.
        for bsz in (64, 63, 62, 61, 64, 61):
            d = ctrl.decide_step_k(num_reqs=bsz, total_scheduled_tokens=bsz)
            self.assertEqual(d.num_spec_tokens, 0)
            self.assertEqual(d.reason, "hysteresis_hold")

        # Clearing deadband (bsz=60 <= 60) requires min_hold_steps=3 consecutive calm steps.
        self.assertEqual(ctrl.decide_step_k(num_reqs=60, total_scheduled_tokens=60).num_spec_tokens, 0)
        self.assertEqual(ctrl.decide_step_k(num_reqs=60, total_scheduled_tokens=60).num_spec_tokens, 0)
        d_up = ctrl.decide_step_k(num_reqs=60, total_scheduled_tokens=60)
        self.assertEqual(d_up.num_spec_tokens, 1)
        self.assertTrue(d_up.reason.startswith("upgrade:"))

        # Stepping further down to bsz=28 (<= 32 - 4) upgrades 1 -> 2 after hold steps.
        self.assertEqual(ctrl.decide_step_k(num_reqs=28, total_scheduled_tokens=56).num_spec_tokens, 1)
        self.assertEqual(ctrl.decide_step_k(num_reqs=28, total_scheduled_tokens=56).num_spec_tokens, 1)
        self.assertEqual(ctrl.decide_step_k(num_reqs=28, total_scheduled_tokens=56).num_spec_tokens, 2)
        self.assertEqual(ctrl.upgrade_events, 2)

    def test_encoder_token_surge_mm_ratio_and_uncapped_recovery(self) -> None:
        ctrl = self._make_controller(min_hold_steps=1)
        # Active ViT encoder immediately forces k=0 even at small batch size.
        d_enc = ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=24, num_encoder_inputs=2)
        self.assertEqual(d_enc.num_spec_tokens, 0)
        self.assertEqual(d_enc.reason, "encoder_active")

        # Token surge (chunked prefill) forces k=0.
        ctrl = self._make_controller(min_hold_steps=1)
        d_tok = ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=2048)
        self.assertEqual(d_tok.num_spec_tokens, 0)
        self.assertEqual(d_tok.reason, "token_surge")

        # Multimodal ratio >= 0.5 caps k to mm_max_k (0).
        ctrl = self._make_controller(min_hold_steps=1)
        d_mm = ctrl.decide_step_k(num_reqs=10, total_scheduled_tokens=30, num_mm_reqs=5)
        self.assertEqual(d_mm.num_spec_tokens, 0)
        self.assertEqual(d_mm.reason, "mm_ratio")

        # Uncapped single-tier schedule (max_bsz == max_num_seqs) recovers cleanly after spike.
        cfg_uncapped = self.dm.DynamicMTPConfig(
            enabled=True,
            schedule=((1, 4, 1),),
            hysteresis_reqs=4,
            min_hold_steps=1,
            disable_on_encoder_active=True,
        )
        ctrl_small = self.dm.DynamicMTPController(cfg_uncapped, max_num_seqs=4, max_spec_tokens=1)
        self.assertEqual(
            ctrl_small.decide_step_k(num_reqs=3, total_scheduled_tokens=6, num_encoder_inputs=1).num_spec_tokens, 0
        )
        self.assertEqual(
            ctrl_small.decide_step_k(num_reqs=3, total_scheduled_tokens=3, num_encoder_inputs=0).num_spec_tokens, 1
        )

    def test_acceptance_guard_probe_recovery_and_per_req_mask(self) -> None:
        ctrl = self._make_controller(
            min_hold_steps=1,
            min_accept_rate=0.4,
            ema_decay=0.5,
            min_accept_samples=4,
            probe_interval_steps=3,
            per_req_skip_low_accept=True,
            req_min_accept_rate=0.3,
            req_min_accept_samples=2,
        )
        # Feed poor acceptance (0/2 per request -> ema=0.0 < 0.4).
        ctrl.observe_verification([("r1", 2, 0), ("r2", 2, 0)])
        self.assertEqual(ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=24).num_spec_tokens, 0)
        self.assertEqual(ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=8).num_spec_tokens, 0)
        # 3rd step emits a single-step k=1 probe!
        d_probe = ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=8)
        self.assertEqual(d_probe.num_spec_tokens, 1)
        self.assertEqual(d_probe.reason, "accept_probe")

        # Recovery: high acceptance raises EWMA above 0.4 and restores k=2.
        ctrl.observe_verification([("r3", 2, 2), ("r4", 2, 2)], finished_req_ids=["r1"])
        self.assertNotIn("r1", ctrl._req_accept_ema)
        ctrl.observe_verification([("r3", 2, 2), ("r4", 2, 2)])
        self.assertEqual(ctrl.decide_step_k(num_reqs=8, total_scheduled_tokens=16).num_spec_tokens, 2)

        # Under FULL ACLGraph (allow_heterogeneous=False), mask MUST stay all-True.
        mask_full = ctrl.select_per_req_spec_mask(
            ["r2", "r3"], req_is_mm={"r2": False, "r3": True}, allow_heterogeneous=False
        )
        self.assertEqual(mask_full, {"r2": True, "r3": True})

        # Under PIECEWISE/Eager (allow_heterogeneous=True), low-accept & MM requests skip.
        mask_pw = ctrl.select_per_req_spec_mask(
            ["r2", "r3", "r4"], req_is_mm={"r2": False, "r3": True, "r4": False}, allow_heterogeneous=True
        )
        self.assertEqual(mask_pw, {"r2": False, "r3": False, "r4": True})


class TestACLGraphAndMambaIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_stub_packages()
        cls.dm = _load_direct("vllm_ascend.worker.v2.spec_decode.dynamic_mtp", DYNAMIC_MTP_PATH)
        cls.patch_mod = _load_direct("vllm_ascend.patch.platform.patch_dynamic_mtp", PATCH_DYNAMIC_MTP_PATH)

    def test_expand_decode_query_lens_covers_zero_draft_full_graph(self) -> None:
        expanded = self.dm.expand_decode_query_lens(
            {3: 32},
            max_num_seqs=128,
            max_k=2,
            num_new_sampled_tokens=1,
            schedule=((1, 32, 2), (33, 64, 1), (65, 128, 0)),
        )
        self.assertEqual(expanded, {1: 128, 2: 64, 3: 32})

        # Even if schedule never lowers to k=0, q=1 must still cover max_num_seqs for ViT/MM/accept guards.
        expanded_mm = self.dm.expand_decode_query_lens(
            {2: 64},
            max_num_seqs=64,
            max_k=1,
            num_new_sampled_tokens=1,
            schedule=((1, 64, 1),),
        )
        self.assertEqual(expanded_mm, {1: 64, 2: 64})

        # Unaligned tier ceiling (end=40) must align up to next capture grid size (48), clamped to max_num_seqs.
        aligned = self.dm.expand_decode_query_lens(
            {},
            max_num_seqs=64,
            max_k=1,
            num_new_sampled_tokens=1,
            schedule=((1, 40, 1), (41, 64, 0)),
            capture_request_sizes=[1, 2, 4, 8, 16, 32, 48, 64],
        )
        self.assertEqual(aligned, {1: 64, 2: 48})

        # Clamped cleanly when next capture bucket exceeds max_num_seqs.
        clamped = self.dm.expand_decode_query_lens(
            {},
            max_num_seqs=44,
            max_k=1,
            num_new_sampled_tokens=1,
            schedule=((1, 40, 1), (41, 44, 0)),
            capture_request_sizes=[1, 2, 4, 8, 16, 32, 48, 64],
        )
        self.assertEqual(clamped, {1: 44, 2: 44})

    def test_compiler_interface_retains_q1_decode_sizes(self) -> None:
        src = COMPILER_INTERFACE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(COMPILER_INTERFACE_PATH))
        fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_decode_cudagraph_batch_sizes"
        )
        sub_mod = ast.Module(body=[fn], type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        def round_up(x: int, y: int) -> int:
            return ((x + y - 1) // y) * y

        ns: dict[str, object] = {"VllmConfig": object, "round_up": round_up}
        exec(compile(sub_mod, str(COMPILER_INTERFACE_PATH), "exec"), ns)
        compute_sizes = ns["_compute_decode_cudagraph_batch_sizes"]

        def make_cfg(query_lens: dict[int, int]):
            return SimpleNamespace(
                speculative_config=SimpleNamespace(num_speculative_tokens=2),
                scheduler_config=SimpleNamespace(max_num_seqs=64),
                compilation_config=SimpleNamespace(
                    cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
                    max_cudagraph_capture_size=36,
                    cudagraph_mode=SimpleNamespace(separate_routine=lambda: True),
                ),
                get_decode_cudagraph_query_lens=lambda q: query_lens,
            )

        # Stock (static k=2 -> q=3 only): sizes < 3 are filtered out.
        stock_sizes = compute_sizes(make_cfg({3: 64}))
        self.assertNotIn(1, stock_sizes)
        self.assertNotIn(2, stock_sizes)
        self.assertIn(3, stock_sizes)

        # Dynamic MTP (q in {1, 2, 3}): q=1 and q=2 decode capture sizes are preserved.
        dyn_sizes = compute_sizes(make_cfg({1: 64, 2: 32, 3: 16}))
        self.assertIn(1, dyn_sizes)
        self.assertIn(2, dyn_sizes)
        self.assertIn(3, dyn_sizes)
        self.assertIn(32, dyn_sizes)

    def test_mamba_hybrid_full_graph_padding_accepts_uniform_q1(self) -> None:
        src = MAMBA_HYBRID_PATH.read_text(encoding="utf-8")
        self.assertIn("if input_batch.num_reqs > 0 and np.all(scheduled_tokens == scheduled_tokens[0]):", src)
        self.assertIn("expected_query_len = int(scheduled_tokens[0])", src)

        # Mirror exact padded FULL graph classification for K_max=2 running k=0 (q=1).
        num_scheduled_spec_tokens = 2
        num_actual, num_padded = 10, 16
        scheduled_tokens = [1] * num_actual
        padded_query_lens = [1] * (num_padded - num_actual)
        num_decode_draft_tokens = [-1] * num_padded
        for i in range(num_actual):
            num_decode_draft_tokens[i] = 0
        expected_q = scheduled_tokens[0] if all(t == scheduled_tokens[0] for t in scheduled_tokens) else (
            num_scheduled_spec_tokens + 1
        )
        if all(q == expected_q for q in padded_query_lens):
            for i in range(num_actual, num_padded):
                num_decode_draft_tokens[i] = padded_query_lens[i - num_actual] - 1
        self.assertEqual(num_decode_draft_tokens, [0] * num_padded)

    def test_aclgraph_specialize_capture_descs_is_complete_and_idempotent(self) -> None:
        src = ACLGRAPH_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(ACLGRAPH_PATH))
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AutoRegressiveAclGraphManager"
        )
        method = next(
            n
            for n in cls_node.body
            if isinstance(n, ast.FunctionDef) and n.name == "_specialize_capture_descs_for_steps"
        )
        sub_mod = ast.Module(body=[method], type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        class FakeSpecDesc:
            def __init__(self, cg_mode, num_tokens, num_reqs, num_speculative_tokens=0):
                self.cg_mode = cg_mode
                self.num_tokens = num_tokens
                self.num_reqs = num_reqs
                self.num_speculative_tokens = num_speculative_tokens

        ns: dict[str, object] = {"SpeculatorBatchDescriptor": FakeSpecDesc}
        exec(compile(sub_mod, str(ACLGRAPH_PATH), "exec"), ns)
        specialize = ns["_specialize_capture_descs_for_steps"]

        base_desc = SimpleNamespace(cg_mode="FULL", num_tokens=16, num_reqs=16)
        mgr = SimpleNamespace(_capture_descs={"FULL": [base_desc]}, _specialized_spec_tokens=False)
        specialize(mgr, 3)
        self.assertTrue(mgr._specialized_spec_tokens)
        descs = mgr._capture_descs["FULL"]
        self.assertEqual([d.num_speculative_tokens for d in descs], [3, 2])
        # Second call must be idempotent (no duplicate expansion).
        specialize(mgr, 3)
        self.assertEqual([d.num_speculative_tokens for d in mgr._capture_descs["FULL"]], [3, 2])

    def test_mtp2_keeps_plain_descriptor_and_mtp3_maps_special_descriptor_without_keyerror(self) -> None:
        acl_src = ACLGRAPH_PATH.read_text(encoding="utf-8")
        # Both fused and non-fused opt-in paths only specialize when num_speculative_steps > 2,
        # so MTP=2 keeps plain BatchExecutionDescriptor keys matching upstream dispatch().
        self.assertGreaterEqual(acl_src.count('getattr(self.speculator, "num_speculative_steps", 0) > 2'), 2)
        self.assertIn("self._specialized_spec_tokens: bool = False", acl_src)

        spec_src = SPECULATOR_PATH.read_text(encoding="utf-8")
        # Hot-path caching in __init__ and propose() avoids per-step env/JSON parsing.
        self.assertIn("self._skip_draft_prefill_on_zero: bool =", spec_src)
        self.assertIn('skip_prefill = getattr(self, "_skip_draft_prefill_on_zero", None)', spec_src)

        # Extract _multi_step_decode and verify MTP=2 plain-descriptor replay & MTP=3 k=2/3 mapping.
        tree = ast.parse(spec_src, filename=str(SPECULATOR_PATH))
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendTargetDependentARSpeculator"
        )
        method = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "_multi_step_decode")
        harness_cls_ast = ast.ClassDef(
            name="Harness",
            bases=[ast.Name(id="FakeBaseSpeculator", ctx=ast.Load())],
            keywords=[],
            body=[method],
            decorator_list=[],
        )
        sub_mod = ast.Module(body=[harness_cls_ast], type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        from contextlib import nullcontext
        from dataclasses import dataclass
        from dataclasses import replace as dc_replace

        class FakeCGMode:
            FULL = "FULL"
            NONE = "NONE"

        @dataclass(frozen=True)
        class FakeBaseDesc:
            cg_mode: str
            num_tokens: int
            num_reqs: int

        @dataclass(frozen=True)
        class FakeSpecDesc(FakeBaseDesc):
            num_speculative_tokens: int = 0

        class FakeBaseSpeculator:
            def _multi_step_decode(self, *args, **kwargs):
                self.fallback_calls.append((args, kwargs))

        class FakeDraftManager:
            def __init__(self, graphs, specialized):
                self.graphs = graphs
                self._specialized_spec_tokens = specialized
                self.replayed = []

            def run_fullgraph(self, desc):
                assert desc in self.graphs, f"KeyError on {desc}"
                self.replayed.append(desc)

        ns: dict[str, object] = {
            "FakeBaseSpeculator": FakeBaseSpeculator,
            "CUDAGraphMode": FakeCGMode,
            "BatchExecutionDescriptor": FakeBaseDesc,
            "SpeculatorBatchDescriptor": FakeSpecDesc,
            "replace": dc_replace,
            "draft_metadata_request_count": lambda *a, **kw: nullcontext(),
            "torch": SimpleNamespace(Tensor=object),
        }
        exec(compile(sub_mod, str(SPECULATOR_PATH), "exec"), ns)
        HarnessBase = ns["Harness"]

        class Harness(HarnessBase):  # type: ignore[misc, valid-type]
            def __init__(self, steps, mgr):
                self.num_speculative_steps = steps
                self.decode_cudagraph_manager = mgr
                self.fallback_calls = []

        # Case 1: MTP=2 keeps plain BatchExecutionDescriptor -> hits graphs[desc] directly.
        plain_desc = FakeBaseDesc(cg_mode=FakeCGMode.FULL, num_tokens=16, num_reqs=16)
        mgr2 = FakeDraftManager({plain_desc: "g2"}, specialized=False)
        h2 = Harness(2, mgr2)
        h2._multi_step_decode(16, False, plain_desc, None, None, 2)
        self.assertEqual(mgr2.replayed, [plain_desc])
        self.assertEqual(h2.fallback_calls, [])

        # Case 2: MTP=3 specialized for k=3 and k=2 -> maps plain_desc cleanly with zero KeyError.
        spec_d3 = FakeSpecDesc(cg_mode=FakeCGMode.FULL, num_tokens=16, num_reqs=16, num_speculative_tokens=3)
        spec_d2 = FakeSpecDesc(cg_mode=FakeCGMode.FULL, num_tokens=16, num_reqs=16, num_speculative_tokens=2)
        mgr3 = FakeDraftManager({spec_d3: "g3", spec_d2: "g2"}, specialized=True)
        h3 = Harness(3, mgr3)
        h3._multi_step_decode(16, False, plain_desc, None, None, 2)
        h3._multi_step_decode(16, False, plain_desc, None, None, 3)
        self.assertEqual(mgr3.replayed, [spec_d2, spec_d3])
        self.assertEqual(h3.fallback_calls, [])

        # Case 3: Uncaptured k falls back safely to NONE/super() instead of raising KeyError.
        h3._multi_step_decode(16, False, plain_desc, None, None, 4)
        self.assertEqual(len(h3.fallback_calls), 1)
        self.assertEqual(h3.fallback_calls[0][0][2].cg_mode, FakeCGMode.NONE)


class TestSchedulerPatchAndSafetyGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_stub_packages()
        cls.dm = _load_direct("vllm_ascend.worker.v2.spec_decode.dynamic_mtp", DYNAMIC_MTP_PATH)
        cls.patch_mod = _load_direct("vllm_ascend.patch.platform.patch_dynamic_mtp", PATCH_DYNAMIC_MTP_PATH)

    def _make_vllm_config(
        self,
        *,
        dp_size: int = 1,
        dcp_size: int = 1,
        is_moe: bool = True,
        max_k: int = 2,
        max_num_seqs: int = 64,
        full_graph: bool = True,
    ):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(
                num_speculative_tokens=max_k,
                num_speculative_tokens_per_batch_size=None,
                prefill_context_kv_only=False,
                prefill_skip_draft_verification=False,
                enable_adaptive_verification=False,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=dp_size, decode_context_parallel_size=dcp_size),
            model_config=SimpleNamespace(is_moe=is_moe),
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: full_graph)
            ),
        )

    def test_dp_moe_and_dcp_fail_closed(self) -> None:
        ok, reason = self.patch_mod.is_dynamic_mtp_supported_for_config(self._make_vllm_config(dp_size=1, is_moe=True))
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        ok_dp_moe, reason_dp = self.patch_mod.is_dynamic_mtp_supported_for_config(
            self._make_vllm_config(dp_size=2, is_moe=True)
        )
        self.assertFalse(ok_dp_moe)
        self.assertEqual(reason_dp, "dp_moe_unsupported")

        ok_dp_dense, _ = self.patch_mod.is_dynamic_mtp_supported_for_config(
            self._make_vllm_config(dp_size=2, is_moe=False)
        )
        self.assertTrue(ok_dp_dense)

        ok_dcp, reason_dcp = self.patch_mod.is_dynamic_mtp_supported_for_config(
            self._make_vllm_config(dcp_size=2, is_moe=True)
        )
        self.assertFalse(ok_dcp)
        self.assertEqual(reason_dcp, "dcp_unsupported")

    def test_sync_and_async_scheduler_hooks_and_idempotency(self) -> None:
        class FakeVllmConfig:
            def __init__(self, inner):
                self.__dict__.update(vars(inner))

            def get_decode_cudagraph_query_lens(self, decode_query_len: int) -> dict[int, int]:
                return {decode_query_len: self.scheduler_config.max_num_seqs}

        class FakeScheduler:
            def __init__(self, vllm_config):
                self.vllm_config = vllm_config
                self.dynamic_sd_lookup = None
                self.requests = {}

            def _update_after_schedule(self, scheduler_output):
                pass

            def update_draft_token_ids(self, draft_token_ids):
                for req_id, toks in zip(draft_token_ids.req_ids, draft_token_ids.draft_token_ids):
                    self.requests[req_id].spec_token_ids = list(toks)

            def update_from_output(self, scheduler_output, model_runner_output):
                return {"ok": True}

        class FakeAsyncScheduler(FakeScheduler):
            def _update_after_schedule(self, scheduler_output):
                super()._update_after_schedule(scheduler_output)
                # AsyncScheduler populates placeholder spec_token_ids using updated num_spec_tokens_to_schedule.
                k = scheduler_output.num_spec_tokens_to_schedule
                for req_id in scheduler_output.num_scheduled_tokens:
                    self.requests[req_id].spec_token_ids = [-1] * k

        # Install twice to verify strict idempotency.
        self.patch_mod.install_dynamic_mtp_patches(FakeVllmConfig, FakeScheduler, FakeAsyncScheduler)
        self.patch_mod.install_dynamic_mtp_patches(FakeVllmConfig, FakeScheduler, FakeAsyncScheduler)

        # 1. Default OFF: query lens untouched, scheduler controller is None.
        with patch.dict(os.environ, {}, clear=True):
            vcfg = FakeVllmConfig(self._make_vllm_config(max_k=2, max_num_seqs=64, full_graph=True))
            self.assertEqual(vcfg.get_decode_cudagraph_query_lens(3), {3: 64})
            sched = FakeAsyncScheduler(vcfg)
            self.assertIsNone(sched._ascend_dynamic_mtp_controller)

        # 2. Enabled ON with FULL graph: query lens expanded, async placeholders match dynamic k.
        env_on = {
            "VLLM_ASCEND_DYNAMIC_MTP": "1",
            "VLLM_ASCEND_DYNAMIC_MTP_CONFIG": json.dumps(
                {
                    "schedule": [[1, 16, 2], [17, 32, 1], [33, 64, 0]],
                    "hysteresis_reqs": 2,
                    "min_hold_steps": 1,
                    "per_req_skip_low_accept": True,
                }
            ),
        }
        with patch.dict(os.environ, env_on, clear=True):
            vcfg = FakeVllmConfig(self._make_vllm_config(max_k=2, max_num_seqs=64, full_graph=True))
            self.assertEqual(vcfg.get_decode_cudagraph_query_lens(3), {1: 64, 2: 32, 3: 16})
            sched = FakeAsyncScheduler(vcfg)
            self.assertIsNotNone(sched._ascend_dynamic_mtp_controller)
            self.assertFalse(sched._ascend_dynamic_mtp_allow_heterogeneous)
            self.assertIsNotNone(sched.dynamic_sd_lookup)

            # High concurrency burst (40 reqs -> k=0): async placeholders MUST be empty []!
            sched.requests = {
                f"r{i}": SimpleNamespace(
                    has_encoder_inputs=False, mm_features=None, is_prefill_chunk=False, num_prompt_tokens=16,
                    num_computed_tokens=32, spec_token_ids=[-1, -1],
                )
                for i in range(40)
            }
            out_burst = SimpleNamespace(
                num_scheduled_tokens={f"r{i}": 1 for i in range(40)},
                total_num_scheduled_tokens=40,
                scheduled_encoder_inputs={},
                skip_drafts=False,
                num_spec_tokens_to_schedule=2,
            )
            sched._update_after_schedule(out_burst)
            self.assertEqual(out_burst.num_spec_tokens_to_schedule, 0)
            self.assertEqual(sched.requests["r0"].spec_token_ids, [])

            # Verification feedback updates EWMA acceptance rate cleanly.
            sched.update_from_output(
                SimpleNamespace(
                    scheduled_spec_decode_tokens={"r0": [10, 11], "r1": [12, 13]},
                    finished_req_ids=["r39"],
                ),
                SimpleNamespace(req_ids=["r0", "r1"], sampled_token_ids=[[10, 11, 99], [55]]),
            )
            self.assertAlmostEqual(sched._ascend_dynamic_mtp_controller.batch_accept_ema, 0.5)

        # 3. PIECEWISE mode allows per-request MM/low-accept skipping without hurting text reqs.
        with patch.dict(os.environ, env_on, clear=True):
            vcfg_pw = FakeVllmConfig(self._make_vllm_config(max_k=2, max_num_seqs=64, full_graph=False))
            sched_pw = FakeAsyncScheduler(vcfg_pw)
            self.assertTrue(sched_pw._ascend_dynamic_mtp_allow_heterogeneous)
            sched_pw.requests = {
                "txt": SimpleNamespace(
                    has_encoder_inputs=False, mm_features=None, is_prefill_chunk=False,
                    num_prompt_tokens=16, num_computed_tokens=32, spec_token_ids=[],
                ),
                "txt2": SimpleNamespace(
                    has_encoder_inputs=False, mm_features=None, is_prefill_chunk=False,
                    num_prompt_tokens=16, num_computed_tokens=32, spec_token_ids=[],
                ),
                "mm": SimpleNamespace(
                    has_encoder_inputs=True, mm_features=[object()], is_prefill_chunk=False,
                    num_prompt_tokens=64, num_computed_tokens=80, spec_token_ids=[],
                ),
            }
            out_mix = SimpleNamespace(
                num_scheduled_tokens={"txt": 1, "txt2": 1, "mm": 1},
                total_num_scheduled_tokens=3,
                scheduled_encoder_inputs={},
                skip_drafts=False,
                num_spec_tokens_to_schedule=2,
            )
            sched_pw._update_after_schedule(out_mix)
            self.assertEqual(out_mix.num_spec_tokens_to_schedule, 2)
            self.assertEqual(sched_pw.requests["txt"].spec_token_ids, [-1, -1])
            self.assertEqual(sched_pw.requests["mm"].spec_token_ids, [])


class TestHygieneAndHardwareProfileCompliance(unittest.TestCase):
    def test_no_chip_name_branches_in_dynamic_mtp_modules(self) -> None:
        chip_pattern = re.compile(r"\b(Ascend910|Ascend950|910B|910C|950DT|310P|Atlas\s*A[235])\b", re.IGNORECASE)
        for path in (DYNAMIC_MTP_PATH, PATCH_DYNAMIC_MTP_PATH):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(chip_pattern.search(text), f"Chip-name reference found in {path}")

    def test_py_compile_all_dynamic_mtp_files(self) -> None:
        for path in (
            DYNAMIC_MTP_PATH,
            PATCH_DYNAMIC_MTP_PATH,
            OPT_CONFIG_PATH,
            COMPILER_INTERFACE_PATH,
            MAMBA_HYBRID_PATH,
            ACLGRAPH_PATH,
            SPECULATOR_PATH,
            Path(__file__),
        ):
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()
