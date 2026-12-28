# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU unit tests for startup TextGR prefill R* auto-calibration."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import py_compile
import re
from statistics import median
import sys
import tempfile
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[4]
OPT_CONFIG_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "opt_config.py"
HC_FUSED_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "hc_fused.py"
MANIFEST_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "FEATURE_LIFECYCLE.json"


def _load_opt_config():
    for pkg in ("vllm_ascend", "vllm_ascend.models", "vllm_ascend.models.qwen4_exp"):
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(REPO_ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = stub
    spec = importlib.util.spec_from_file_location("vllm_ascend.models.qwen4_exp.opt_config", OPT_CONFIG_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vllm_ascend.models.qwen4_exp.opt_config"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_hardware_profile_module(supports_persistent: bool, static_min_rows: int | None):
    mod = types.ModuleType("vllm_ascend.device.hardware_profile")

    class _HardwareCapability:
        QWEN4EXP_HC_PERSISTENT_KERNELS = "QWEN4EXP_HC_PERSISTENT_KERNELS"

    class _Profile:
        def __init__(self) -> None:
            self.qwen4exp_hc_persistent_prefill_min_rows = static_min_rows

        def supports(self, cap) -> bool:
            return supports_persistent and cap == _HardwareCapability.QWEN4EXP_HC_PERSISTENT_KERNELS

    profile = _Profile()
    mod.HardwareCapability = _HardwareCapability  # type: ignore[attr-defined]
    mod.get_current_hardware_profile = lambda: profile  # type: ignore[attr-defined]
    return mod


def _extract_hc_autocalib_ns(opt_mod, *, fake_torch, fake_logger, stock_fn, decomp_fn, norm_ok=True):
    """AST-load only the TextGR auto-calibration symbols from hc_fused.py without vllm/torch."""
    source = HC_FUSED_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HC_FUSED_PATH))
    wanted_assigns = {
        "_TEXTGR_AUTOCALIB_BUCKETS",
        "_TEXTGR_AUTOCALIB_WARMUP_ITERS",
        "_TEXTGR_AUTOCALIB_MEASURE_ITERS",
        "_TEXTGR_AUTOCALIB_MIN_SPEEDUP_MARGIN",
        "_TEXTGR_AUTOCALIB_BUDGET_MS",
        "_TEXTGR_AUTOCALIB_WALL_TIMEOUT_MS",
        "_TEXTGR_AUTOCALIB_ATTEMPTED",
    }
    wanted_funcs = {
        "_reset_textgr_autocalib_state",
        "_select_stable_crossover",
        "_time_npu_op_pair",
        "calibrate_textgr_prefill_threshold",
        "_maybe_autocalibrate_textgr_prefill",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_assigns:
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(sub_mod)
    ns: dict[str, object] = {
        "Sequence": object,
        "AscendTextGatedResidual": object,
        "median": median,
        "time": time,
        "torch": fake_torch,
        "logger": fake_logger,
        "_in_aclgraph_capture_or_warmup": lambda: False,
        "can_use_hc_persistent_norm": lambda *_a, **_kw: norm_ok,
        "_run_stock_textgr_mix": stock_fn,
        "_run_decomposed_persistent_textgr_mix": decomp_fn,
        "hc_decomposed_prefill_autocalib_enabled": opt_mod.hc_decomposed_prefill_autocalib_enabled,
        "hc_decomposed_prefill_min_rows": opt_mod.hc_decomposed_prefill_min_rows,
        "hc_decomposed_prefill_static_default": opt_mod.hc_decomposed_prefill_static_default,
        "set_calibrated_hc_prefill_min_rows": opt_mod.set_calibrated_hc_prefill_min_rows,
    }
    exec(compile(sub_mod, str(HC_FUSED_PATH), "exec"), ns)
    return ns


class TestTextGRPrefillThresholdPrecedence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.opt = _load_opt_config()

    def tearDown(self) -> None:
        self.opt.set_calibrated_hc_prefill_min_rows(None)

    def test_stock_default_off_and_compile_factors_untouched(self) -> None:
        self.opt.set_calibrated_hc_prefill_min_rows(1024)
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        with patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}):
            self.assertFalse(self.opt.hc_decomposed_prefill_autocalib_enabled({}))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows({}), 0)
            self.assertEqual(self.opt.active_compile_factors({}), {})

    def test_three_tier_precedence_env_over_calibrated_over_hardware_profile(self) -> None:
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        with patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}):
            # Tier 3: HardwareProfile static default when calibrated is None.
            self.opt.set_calibrated_hc_prefill_min_rows(None)
            env_pers = {"VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1"}
            self.assertTrue(self.opt.hc_decomposed_prefill_autocalib_enabled(env_pers))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_pers), 2048)

            # Tier 2: Calibrated R* overrides HardwareProfile static default.
            self.opt.set_calibrated_hc_prefill_min_rows(1024)
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_pers), 1024)
            self.assertEqual(
                self.opt.hc_decomposed_prefill_min_rows(
                    {"VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1", "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": "auto"}
                ),
                1024,
            )

            # Tier 2 calibrated R*=0 (stock wins all buckets) overrides static 2048.
            self.opt.set_calibrated_hc_prefill_min_rows(0)
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_pers), 0)

            # Explicit static/profile skips calibrated R* and disables auto-calibration.
            for kw in ("static", "profile", "STATIC"):
                env_static = {
                    "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1",
                    "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": kw,
                }
                self.assertFalse(self.opt.hc_decomposed_prefill_autocalib_enabled(env_static))
                self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_static), 2048)

            # Tier 1: Explicit numeric env override beats calibrated R* and HardwareProfile.
            self.opt.set_calibrated_hc_prefill_min_rows(1024)
            env_pin = {
                "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1",
                "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": "4096",
            }
            self.assertFalse(self.opt.hc_decomposed_prefill_autocalib_enabled(env_pin))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_pin), 4096)

            env_disable = {
                "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1",
                "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": "0",
            }
            self.assertFalse(self.opt.hc_decomposed_prefill_autocalib_enabled(env_disable))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_disable), 0)

    def test_unsupported_hardware_profile_gates_default_autocalib(self) -> None:
        fake_hp = _make_fake_hardware_profile_module(False, None)
        with patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}):
            env_pers = {"VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1"}
            self.assertFalse(self.opt.hc_decomposed_prefill_autocalib_enabled(env_pers))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_pers), 0)
            # Explicit 'auto' permits opt-in probing on uncalibrated profiles, falling back to 0 if uncalibrated.
            env_auto = {
                "VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1",
                "VLLM_ASCEND_HC_DECOMPOSED_PREFILL_MIN_ROWS": "auto",
            }
            self.assertTrue(self.opt.hc_decomposed_prefill_autocalib_enabled(env_auto))
            self.assertEqual(self.opt.hc_decomposed_prefill_min_rows(env_auto), 0)


class TestStableCrossoverSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.opt = _load_opt_config()
        fake_torch = SimpleNamespace(
            bfloat16="bfloat16",
            compiler=SimpleNamespace(is_compiling=lambda: False),
            inference_mode=lambda: nullcontext(),
        )
        cls.ns = _extract_hc_autocalib_ns(
            cls.opt,
            fake_torch=fake_torch,
            fake_logger=SimpleNamespace(info=MagicMock(), warning_once=MagicMock()),
            stock_fn=lambda *_a: None,
            decomp_fn=lambda *_a: None,
        )
        cls.select = staticmethod(cls.ns["_select_stable_crossover"])

    def test_crossover_patterns(self) -> None:
        # Wins stably from 1024 onward (order-independent input).
        self.assertEqual(
            self.select([(2048, 0.50, 0.40), (512, 0.20, 0.25), (4096, 1.00, 0.70), (1024, 0.35, 0.30)]),
            1024,
        )
        # Noisy win at 512 followed by loss at 1024 -> first stable crossover is 2048.
        self.assertEqual(
            self.select([(512, 0.20, 0.15), (1024, 0.30, 0.32), (2048, 0.50, 0.40), (4096, 1.00, 0.75)]),
            2048,
        )
        # Wins at every bucket -> 512.
        self.assertEqual(
            self.select([(512, 0.20, 0.15), (1024, 0.30, 0.20), (2048, 0.50, 0.35), (4096, 1.00, 0.70)]),
            512,
        )
        # Wins only at largest bucket -> 4096.
        self.assertEqual(
            self.select([(512, 0.20, 0.25), (1024, 0.30, 0.35), (2048, 0.50, 0.52), (4096, 1.00, 0.80)]),
            4096,
        )
        # Regresses on largest bucket -> 0 (keep stock).
        self.assertEqual(
            self.select([(512, 0.20, 0.15), (1024, 0.30, 0.25), (2048, 0.50, 0.40), (4096, 1.00, 1.10)]),
            0,
        )
        # Within 3% noise band -> not a stable win -> 0.
        self.assertEqual(
            self.select([(512, 1.00, 0.99), (1024, 1.00, 0.98), (2048, 1.00, 0.98), (4096, 1.00, 0.98)]),
            0,
        )
        # NaN / non-positive timings rejected safely -> 0.
        self.assertEqual(
            self.select([(512, math.nan, 0.10), (1024, 0.0, 0.10), (2048, 0.50, -0.10), (4096, 1.00, math.nan)]),
            0,
        )
        self.assertEqual(self.select([]), 0)


class _FakeBuf:
    def __init__(self, rows: int, cols: int, device) -> None:
        self.shape = (rows, cols)
        self.device = device
        self.ndim = 2

    def __getitem__(self, key):
        if isinstance(key, slice):
            stop = self.shape[0] if key.stop is None else key.stop
            return _FakeBuf(stop, self.shape[1], self.device)
        raise TypeError("Unexpected slice")


class _FakeDevice:
    def __init__(self, device_type: str = "npu", index: int = 0) -> None:
        self.type = device_type
        self.index = index

    def __str__(self) -> str:
        return f"{self.type}:{self.index}"


def _make_probe_module(device_type: str = "npu", use_combine: bool = True):
    dev = _FakeDevice(device_type, 0)
    gamma = SimpleNamespace(device=dev, dtype="float32")
    return SimpleNamespace(
        _textgr_enabled=True,
        _textgr_gamma=gamma,
        _textgr_nz_down=object(),
        _textgr_nz_up=object(),
        _textgr_up=object(),
        _hc_decomposed_prefill_min_rows=2048,
        hyper_hidden_size=8192,
        hc_count=4,
        use_combine=use_combine,
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=256),
        _merged_textgr_down=lambda: object(),
    )


class TestTextGRStartupEventCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.opt = _load_opt_config()

    def tearDown(self) -> None:
        self.opt.set_calibrated_hc_prefill_min_rows(None)

    def _build_harness(self, latency_map: dict[tuple[str, int], float], *, stock_err=None, has_event=True):
        clock = {"now": 0.0}
        sync_calls = {"count": 0}
        alloc_shapes: list[tuple[int, int]] = []
        op_calls: list[tuple[str, int]] = []

        class _FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing
                self.ts = 0.0

            def record(self) -> None:
                self.ts = clock["now"]

            def synchronize(self) -> None:
                sync_calls["count"] += 1

            def elapsed_time(self, end_event: _FakeEvent) -> float:
                return end_event.ts - self.ts

        def _stock_fn(x, *_args):
            op_calls.append(("stock", x.shape[0]))
            if stock_err is not None:
                raise stock_err
            clock["now"] += latency_map[("stock", x.shape[0])]

        def _decomp_fn(x, *_args):
            op_calls.append(("decomp", x.shape[0]))
            clock["now"] += latency_map[("decomp", x.shape[0])]

        def _fake_full(shape, _fill, dtype=None, device=None):
            alloc_shapes.append(tuple(shape))
            return _FakeBuf(shape[0], shape[1], device)

        warmup_sync_calls = {"count": 0}
        fake_npu = (
            SimpleNamespace(
                Event=_FakeEvent,
                synchronize=lambda: warmup_sync_calls.__setitem__("count", warmup_sync_calls["count"] + 1),
            )
            if has_event
            else SimpleNamespace()
        )
        fake_torch = SimpleNamespace(
            bfloat16="bfloat16",
            npu=fake_npu,
            full=_fake_full,
            compiler=SimpleNamespace(is_compiling=lambda: False),
            inference_mode=lambda: nullcontext(),
        )
        fake_logger = SimpleNamespace(info=MagicMock(), warning_once=MagicMock())
        ns = _extract_hc_autocalib_ns(
            self.opt,
            fake_torch=fake_torch,
            fake_logger=fake_logger,
            stock_fn=_stock_fn,
            decomp_fn=_decomp_fn,
        )
        return ns, fake_logger, sync_calls, alloc_shapes, warmup_sync_calls

    def test_event_calibration_selects_crossover_and_is_idempotent(self) -> None:
        latencies = {
            ("stock", 512): 0.18, ("decomp", 512): 0.24,
            ("stock", 1024): 0.36, ("decomp", 1024): 0.29,
            ("stock", 2048): 0.72, ("decomp", 2048): 0.50,
            ("stock", 4096): 1.45, ("decomp", 4096): 0.92,
        }
        ns, fake_logger, sync_calls, alloc_shapes, warmup_sync_calls = self._build_harness(latencies)
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        m1, m2 = _make_probe_module(), _make_probe_module()
        with (
            patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}),
            patch.dict("os.environ", {"VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1"}, clear=False),
        ):
            r1 = ns["_maybe_autocalibrate_textgr_prefill"]([m1, m2])
            self.assertEqual(r1, 1024)
            self.assertEqual(self.opt.get_calibrated_hc_prefill_min_rows(), 1024)
            self.assertEqual(m1._hc_decomposed_prefill_min_rows, 1024)
            self.assertEqual(m2._hc_decomposed_prefill_min_rows, 1024)
            self.assertEqual(alloc_shapes, [(4096, 8192)])
            self.assertEqual(sync_calls["count"], 4)
            self.assertEqual(warmup_sync_calls["count"], 1)
            fake_logger.info.assert_called_once()
            # Second call with same signature must not re-benchmark.
            m3 = _make_probe_module()
            r2 = ns["_maybe_autocalibrate_textgr_prefill"]([m3])
            self.assertEqual(r2, 1024)
            self.assertEqual(m3._hc_decomposed_prefill_min_rows, 1024)
            self.assertEqual(len(alloc_shapes), 1)

    def test_exception_and_missing_event_fallback_to_hardware_profile_with_warning(self) -> None:
        latencies = {("stock", r): 0.5 for r in (512, 1024, 2048, 4096)}
        ns, fake_logger, _, _, _ = self._build_harness(latencies, stock_err=RuntimeError("aclnn failure"))
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        mod = _make_probe_module()
        with (
            patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}),
            patch.dict("os.environ", {"VLLM_ASCEND_HC_DECOMPOSED_PERSISTENT": "1"}, clear=False),
        ):
            resolved = ns["_maybe_autocalibrate_textgr_prefill"]([mod])
            self.assertEqual(resolved, 2048)
            self.assertIsNone(self.opt.get_calibrated_hc_prefill_min_rows())
            fake_logger.warning_once.assert_called_once()

        ns_no_ev, log_no_ev, _, _, _ = self._build_harness(latencies, has_event=False)
        with patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}):
            self.assertIsNone(ns_no_ev["calibrate_textgr_prefill_threshold"](_make_probe_module()))
            log_no_ev.warning_once.assert_called_once()

    def test_device_budget_truncation_always_falls_back_even_if_first_bucket_won(self) -> None:
        # Truncation is driven by cumulative device Event time, not wall-clock.
        # measure_iters=3 -> bucket 512 device time = 3*(20+15)=105ms >= budget 100ms,
        # so the sweep truncates before bucket 1024 even though 512 already won (>3%).
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        for case_latencies in (
            # Case 1: first bucket loses, device budget truncates before larger buckets.
            {("stock", 512): 20.0, ("decomp", 512): 25.0, ("stock", 1024): 30.0, ("decomp", 1024): 20.0},
            # Case 2: first bucket wins (>3%), device budget truncates -> must NOT accept R*=512.
            {("stock", 512): 20.0, ("decomp", 512): 15.0, ("stock", 1024): 30.0, ("decomp", 1024): 35.0},
        ):
            ns, fake_logger, _, _, _ = self._build_harness(case_latencies)
            with patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}):
                res = ns["calibrate_textgr_prefill_threshold"](
                    _make_probe_module(), buckets=(512, 1024), budget_ms=100.0
                )
                self.assertIsNone(res)
                fake_logger.warning_once.assert_called_once()

    def test_slow_wall_fast_device_does_not_false_fallback(self) -> None:
        # Concurrent cold start: host wall-clock stretches to 500ms (would have
        # false-killed under the old 100ms wall budget) but device Event time is
        # only ~14ms (< budget). Calibration must succeed and produce R*, not None.
        latencies = {
            ("stock", 512): 0.18, ("decomp", 512): 0.24,
            ("stock", 1024): 0.36, ("decomp", 1024): 0.29,
            ("stock", 2048): 0.72, ("decomp", 2048): 0.50,
            ("stock", 4096): 1.45, ("decomp", 4096): 0.92,
        }
        ns, fake_logger, _, _, _ = self._build_harness(latencies)
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        ticks = iter([0.0] + [0.5] * 12)  # t0=0, then wall=500ms (< wall_timeout 2000)
        with (
            patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}),
            patch.object(time, "monotonic", side_effect=lambda: next(ticks)),
        ):
            res = ns["calibrate_textgr_prefill_threshold"](
                _make_probe_module(), budget_ms=100.0, wall_timeout_ms=2000.0
            )
            self.assertEqual(res, 1024)
            fake_logger.warning_once.assert_not_called()

    def test_wall_timeout_hard_limit_falls_back(self) -> None:
        # Device time is fast (< budget) but wall-clock exceeds the loose
        # wall_timeout_ms hard ceiling (genuine hang/deadlock guard) -> safe None.
        latencies = {
            ("stock", 512): 0.2, ("decomp", 512): 0.1,
            ("stock", 1024): 0.3, ("decomp", 1024): 0.2,
        }
        ns, fake_logger, _, _, _ = self._build_harness(latencies)
        fake_hp = _make_fake_hardware_profile_module(True, 2048)
        ticks = iter([0.0, 0.5, 2.5, 2.5, 2.5])  # idx0 wall=500ms ok; idx1 wall=2500ms >= 2000
        with (
            patch.dict(sys.modules, {"vllm_ascend.device.hardware_profile": fake_hp}),
            patch.object(time, "monotonic", side_effect=lambda: next(ticks)),
        ):
            res = ns["calibrate_textgr_prefill_threshold"](
                _make_probe_module(), buckets=(512, 1024), budget_ms=100.0, wall_timeout_ms=2000.0
            )
            self.assertIsNone(res)
            fake_logger.warning_once.assert_called_once()

    def test_capturing_or_compiling_skips_calibration(self) -> None:
        latencies = {("stock", 512): 0.2, ("decomp", 512): 0.1}
        ns, _, _, alloc_shapes, _ = self._build_harness(latencies)
        ns["_in_aclgraph_capture_or_warmup"] = lambda: True
        self.assertIsNone(ns["calibrate_textgr_prefill_threshold"](_make_probe_module()))
        self.assertEqual(alloc_shapes, [])

    def test_prepare_model_textgr_weights_compatible_with_minimal_scope_and_triggers_hook(self) -> None:
        tree = ast.parse(HC_FUSED_PATH.read_text(encoding="utf-8"), filename=str(HC_FUSED_PATH))
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_textgr_weights"
        )
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod_ast)

        class _Weight:
            def untyped_storage(self):
                return SimpleNamespace(nbytes=lambda: 128)

        class _DummyModule:
            def __init__(self) -> None:
                self._textgr_nz_down = _Weight()
                self._textgr_nz_up = _Weight()

            def modules(self):
                return [self]

            def prepare_textgr_weights(self) -> None:
                pass

            def prepare_textgr_nz_weights(self) -> bool:
                return True

        # Minimal scope (matching existing AST-extraction tests): no NameError.
        logger_min = SimpleNamespace(info=MagicMock())
        scope_min = {"torch": SimpleNamespace(nn=SimpleNamespace(Module=object)), "AscendTextGatedResidual": _DummyModule, "logger": logger_min}
        exec(compile(mod_ast, str(HC_FUSED_PATH), "exec"), scope_min)
        scope_min["prepare_model_textgr_weights"](_DummyModule())
        logger_min.info.assert_called_once()

        # Full scope: invokes _maybe_autocalibrate_textgr_prefill with prepared modules.
        hook = MagicMock()
        logger_full = SimpleNamespace(info=MagicMock())
        scope_full = {
            "torch": SimpleNamespace(nn=SimpleNamespace(Module=object)),
            "AscendTextGatedResidual": _DummyModule,
            "logger": logger_full,
            "_maybe_autocalibrate_textgr_prefill": hook,
        }
        exec(compile(mod_ast, str(HC_FUSED_PATH), "exec"), scope_full)
        m = _DummyModule()
        scope_full["prepare_model_textgr_weights"](m)
        hook.assert_called_once_with([m])


class TestHardwareProfileAndHygieneCompliance(unittest.TestCase):
    def test_no_chip_name_branches_or_sensitive_strings(self) -> None:
        opt_src = OPT_CONFIG_PATH.read_text(encoding="utf-8")
        hc_src = HC_FUSED_PATH.read_text(encoding="utf-8")
        manifest_src = MANIFEST_PATH.read_text(encoding="utf-8")
        # Extract only newly added autocalib region in hc_fused.py.
        autocalib_src = hc_src[hc_src.index("_TEXTGR_AUTOCALIB_BUCKETS") :]
        for label, text in (("opt_config.py", opt_src), ("hc_fused autocalib", autocalib_src)):
            self.assertNotRegex(text, r"Ascend910|Ascend950|910B|910C|950DT", f"Chip string in {label}")
            self.assertNotIn("get_ascend_device_type", text, f"Direct device type check in {label}")
        ip_re = re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")
        for path in (OPT_CONFIG_PATH, HC_FUSED_PATH, MANIFEST_PATH, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("op-" + "wiki", text.lower(), f"Prohibited token in {path.name}")
            self.assertNotIn("/" + "Users/", text, f"Absolute local path in {path.name}")
            self.assertIsNone(ip_re.search(text), f"Private IP in {path.name}")
        # Validate JSON and py_compile cleanly.
        manifest = json.loads(manifest_src)
        self.assertIn("hc_decomposed_prefill_min_rows", manifest["features"])
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, p in enumerate((OPT_CONFIG_PATH, HC_FUSED_PATH, Path(__file__))):
                py_compile.compile(str(p), cfile=str(Path(tmpdir) / f"m_{idx}.pyc"), doraise=True)


if __name__ == "__main__":
    unittest.main()
