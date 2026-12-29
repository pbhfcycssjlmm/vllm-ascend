# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU pure-stdlib Py3.9-compatible unit tests for T-63 manual fusion ports.

Validates both opt-in manual fast paths without requiring NPU/torch/vllm:
  1. ``VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE`` (single INT8 dynamic quant
     shared across local AllGather routed + A8_INT_FUSED shared experts).
  2. ``VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT`` (version-guarded ``refill_derived``
     tap-major [K, C] PLE conv weight cache eliminating per-step Transpose/Cast).
"""

from __future__ import annotations

import ast
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[4]
OPT_CONFIG_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "opt_config.py"
FUSED_MOE_PATH = REPO_ROOT / "vllm_ascend" / "ops" / "fused_moe" / "fused_moe.py"
ROUTED_PATH = REPO_ROOT / "vllm_ascend" / "ops" / "fused_moe" / "routed_experts.py"
SHARED_PATH = REPO_ROOT / "vllm_ascend" / "ops" / "fused_moe" / "shared_experts.py"
TRITON_PLE_PATH = REPO_ROOT / "vllm_ascend" / "ops" / "triton_ple.py"
PLE_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "ple.py"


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


def _compile_ast_nodes(path: Path, names: tuple[str, ...], ns: dict[str, object], class_name: str | None = None):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = tree.body
    if class_name is not None:
        cls = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name)
        body = cls.body
    wanted = set(names)
    selected = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in selected} == wanted, f"Missing {wanted - {n.name for n in selected}} in {path}"
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(sub_mod)
    exec(compile(sub_mod, str(path), "exec"), ns)
    return ns


class _FakeTensor:
    def __init__(self, rows: list[list[float]], dtype: str = "bf16", device: str = "npu", contiguous: bool = True):
        self._rows = [list(r) for r in rows]
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous
        self._version = 0
        self._ptr = id(self._rows)
        self.transpose_calls = 0
        self.to_calls = 0

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def squeeze(self, dim: int) -> "_FakeTensor":
        del dim
        return self

    def to(self, *, dtype: str) -> "_FakeTensor":
        self.to_calls += 1
        out = _FakeTensor(self._rows, dtype=dtype, device=self.device, contiguous=self._contiguous)
        return out

    def transpose(self, d0: int, d1: int) -> "_FakeTensor":
        assert (d0, d1) == (0, 1)
        self.transpose_calls += 1
        cols = self.shape[1]
        transposed = [[self._rows[r][c] for r in range(self.shape[0])] for c in range(cols)]
        return _FakeTensor(transposed, dtype=self.dtype, device=self.device, contiguous=False)

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(self._rows, dtype=self.dtype, device=self.device, contiguous=True)

    def copy_(self, other: "_FakeTensor") -> "_FakeTensor":
        self._rows[:] = [list(r) for r in other._rows]
        self._version += 1
        return self


class TestFusionPortRegistryAndEligibility(unittest.TestCase):
    def test_flags_default_off_and_runtime_only(self) -> None:
        opt = _load_opt_config()
        self.assertFalse(opt.moe_shared_routed_quant_reuse({}))
        self.assertFalse(opt.ple_prepack_conv_weight({}))
        self.assertTrue(opt.moe_shared_routed_quant_reuse({"VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE": "1"}))
        self.assertTrue(opt.ple_prepack_conv_weight({"VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT": "true"}))
        self.assertEqual(
            opt.active_compile_factors(
                {
                    "VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE": "1",
                    "VLLM_ASCEND_PLE_PREPACK_CONV_WEIGHT": "1",
                }
            ),
            {},
        )

    def test_no_device_name_string_branches_in_new_code(self) -> None:
        targets = (
            (FUSED_MOE_PATH, "AscendMoERunner", "_can_share_a8_int_quant"),
            (FUSED_MOE_PATH, None, "_run_dynamic_int8_quant"),
            (TRITON_PLE_PATH, None, "_resolve_weights_by_tap"),
            (PLE_PATH, None, "_get_or_update_prepacked_ple_weights"),
            (PLE_PATH, None, "_ple_conv_ascend"),
        )
        for path, cls_name, fn_name in targets:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            body = tree.body
            if cls_name is not None:
                cls = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls_name)
                body = cls.body
            fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
            snippet = ast.get_source_segment(src, fn) or ""
            for forbidden in ("910B", "910C", "950DT", "Ascend910", "get_ascend_device_type"):
                self.assertNotIn(forbidden, snippet, f"Forbidden {forbidden} in {path}:{fn_name}")


class TestMoeSharedRoutedQuantReuse(unittest.TestCase):
    def _build_can_share(self, *, flag_on: bool = True, batch_inv: bool = False, hw_ok: bool = True, comm="ALLGATHER"):
        cap_sentinel = object()
        fake_torch = SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32", int8="int8", float8_e4m3fn="fp8")
        fake_quant = SimpleNamespace(W8A8="W8A8", W4A8="W4A8", W4A8MXFP="W4A8MXFP", NONE="NONE")
        fake_path = SimpleNamespace(A8_INT_FUSED="A8_INT_FUSED", LINEAR_WRAPPER="LINEAR_WRAPPER")
        fake_comm = SimpleNamespace(ALLGATHER="ALLGATHER", MC2="MC2", FUSED_MC2="FUSED_MC2")
        ns: dict[str, object] = {
            "torch": fake_torch,
            "ascend_envs": SimpleNamespace(VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=flag_on),
            "envs": SimpleNamespace(VLLM_BATCH_INVARIANT=batch_inv),
            "HardwareCapability": SimpleNamespace(GRAPH_NORM_QUANT_FUSION=cap_sentinel),
            "get_current_hardware_profile": lambda: SimpleNamespace(
                supports=lambda c: c is cap_sentinel and hw_ok
            ),
            "QuantType": fake_quant,
            "SharedExpertMLPPath": fake_path,
            "has_lora": lambda ctx: bool(ctx),
            "_EXTRA_CTX": object(),
            "MoECommType": fake_comm,
            "get_moe_comm_type_for_layer": lambda _ctx, _name: getattr(fake_comm, comm),
        }
        _compile_ast_nodes(FUSED_MOE_PATH, ("_can_share_a8_int_quant",), ns, class_name="AscendMoERunner")
        return ns["_can_share_a8_int_quant"], fake_quant, fake_path

    def _make_runner(self, quant_type="W4A8", shared_path="A8_INT_FUSED", **overrides):
        cfg = SimpleNamespace(
            is_sequence_parallel=overrides.get("sp", False),
            dp_size=overrides.get("dp", 1),
            pcp_size=overrides.get("pcp", 1),
            tp_group=SimpleNamespace(world_size=overrides.get("tp", 1)),
        )
        shared = SimpleNamespace(
            _select_mlp_path=lambda: shared_path,
            lora_context=overrides.get("shared_lora", None),
        )
        act_quant_type = overrides.get("act_quant_type", "int8")
        routed_scheme = overrides.get("routed_scheme", SimpleNamespace(act_quant_type=act_quant_type))
        routed = SimpleNamespace(
            _ascend_moe_lora_context=overrides.get("routed_lora", None),
            apply_router_weight_on_input=overrides.get("router_weight_on_input", False),
            quant_method=SimpleNamespace(quant_method=routed_scheme),
        )
        return SimpleNamespace(
            ascend_shared_experts=overrides.get("shared", shared),
            _megamoe_shared_expert_fused=overrides.get("megamoe_fused", False),
            quant_type=quant_type,
            routed_experts=routed,
            moe_config=cfg,
            layer_name="layers.0.mlp",
        )

    def test_positive_w4a8_and_w8a8_and_all_negative_guards(self) -> None:
        fn, q, p = self._build_can_share(flag_on=True, hw_ok=True, comm="ALLGATHER")
        h = _FakeTensor([[1.0, 2.0]], dtype="bf16")
        self.assertTrue(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED), h, h, False))
        self.assertTrue(fn(self._make_runner(q.W8A8, p.A8_INT_FUSED), h, h, False))
        # Negative guards
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED), h, h, True))  # multistream overlap
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, megamoe_fused=True), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED), h, _FakeTensor([[1.0, 2.0]]), False))
        self.assertFalse(fn(self._make_runner(q.W4A8MXFP, p.A8_INT_FUSED), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W8A8, p.A8_INT_FUSED, act_quant_type="fp8"), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W8A8, p.A8_INT_FUSED, routed_scheme=None), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.LINEAR_WRAPPER), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, routed_lora=True), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, tp=2), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, dp=2), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, pcp=2), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, sp=True), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED, router_weight_on_input=True), h, h, False))
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED), _FakeTensor([], dtype="bf16"), _FakeTensor([], dtype="bf16"), False))
        fp32_h = _FakeTensor([[1.0, 2.0]], dtype="fp32")
        self.assertFalse(fn(self._make_runner(q.W4A8, p.A8_INT_FUSED), fp32_h, fp32_h, False))

        # Flag OFF, batch-invariant, unsupported HardwareProfile, non-ALLGATHER
        for kw in (
            dict(flag_on=False),
            dict(batch_inv=True),
            dict(hw_ok=False),
            dict(comm="MC2"),
        ):
            fn2, q2, p2 = self._build_can_share(**kw)
            self.assertFalse(fn2(self._make_runner(q2.W4A8, p2.A8_INT_FUSED), h, h, False), f"Failed guard {kw}")

    def test_shared_forward_skips_prepare_quant_when_prequantized(self) -> None:
        prep_calls: list[object] = []
        enqueued: list[object] = []
        path_enum = SimpleNamespace(A8_INT_FUSED="A8_INT_FUSED", LINEAR_WRAPPER="LINEAR_WRAPPER")
        mode_enum = SimpleNamespace(
            TENSOR_PARALLEL="TP",
            SHARED_EXPERT_DATA_PARALLEL_ONLY="SEDP",
            SEQUENCE_PARALLEL_ONLY="SP",
            FINE_GRAINED_TENSOR_PARALLEL="FGTP",
        )

        class _NoopCtx:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        ns: dict[str, object] = {
            "PreparedSharedExpertInput": object,
            "RoutedMoEMilestones": object,
            "SubmittedSharedExpertGateUp": object,
            "LinearInput": object,
            "PreparedSharedExpertExecution": lambda **kw: SimpleNamespace(**kw),
            "SharedExpertParallelMode": mode_enum,
            "SharedExpertMLPPath": path_enum,
            "npu_stream_switch": lambda *_a, **_kw: _NoopCtx(),
            "shared_experts_calculation_stream": lambda: None,
            "torch": SimpleNamespace(Tensor=_FakeTensor),
        }
        _compile_ast_nodes(SHARED_PATH, ("forward",), ns, class_name="AscendSharedExperts")
        fwd = ns["forward"]

        h = _FakeTensor([[1.0, 2.0]])
        q_pair = (_FakeTensor([[1, 2]], dtype="int8"), _FakeTensor([[0.5]], dtype="fp32"))

        def _make_shared():
            return SimpleNamespace(
                _megamoe_shared_weights_disposed=False,
                multistream_overlap=False,
                parallel_mode=lambda: mode_enum.TENSOR_PARALLEL,
                _prepare_execution_input=lambda inp, _m, _mode: (inp.hidden_states, None),
                _select_mlp_path=lambda: path_enum.A8_INT_FUSED,
                _prepare_gate_up_input=lambda x: prep_calls.append(x) or ("fresh_q", "fresh_s"),
                enqueue_gate_up_after_router=lambda pe, _ev: enqueued.append(pe) or SimpleNamespace(local_dp_metadata=None),
                _finish_shared_mlp=lambda _sub, _m: "shared_out",
            )

        # With prequantized_gate_up_input -> skips _prepare_gate_up_input, keeps BF16 hidden_states for gate!
        res1 = fwd(_make_shared(), SimpleNamespace(hidden_states=h), SimpleNamespace(router_output_ready=None), prequantized_gate_up_input=q_pair)
        self.assertEqual(res1, "shared_out")
        self.assertEqual(prep_calls, [])
        self.assertIs(enqueued[-1].gate_up_input, q_pair)
        self.assertIs(enqueued[-1].hidden_states, h)

        # Without prequantized_gate_up_input (Stock) -> calls _prepare_gate_up_input
        res2 = fwd(_make_shared(), SimpleNamespace(hidden_states=h), SimpleNamespace(router_output_ready=None))
        self.assertEqual(res2, "shared_out")
        self.assertEqual(len(prep_calls), 1)
        self.assertEqual(enqueued[-1].gate_up_input, ("fresh_q", "fresh_s"))


class TestPlePrepackConvWeight(unittest.TestCase):
    def test_resolve_weights_by_tap_reuses_valid_and_falls_back(self) -> None:
        ns: dict[str, object] = {"torch": SimpleNamespace(Tensor=_FakeTensor)}
        _compile_ast_nodes(TRITON_PLE_PATH, ("_resolve_weights_by_tap",), ns)
        resolve_fn = ns["_resolve_weights_by_tap"]

        w = _FakeTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="bf16", device="npu")
        prepacked = _FakeTensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype="bf16", device="npu", contiguous=True)
        # Valid prepacked tensor -> zero transpose calls, exact identity returned
        out = resolve_fn(w, prepacked)
        self.assertIs(out, prepacked)
        self.assertEqual(w.transpose_calls, 0)

        # Fallback on None, wrong shape, wrong dtype, wrong device, or non-contiguous
        for bad in (
            None,
            _FakeTensor([[1.0, 4.0]], dtype="bf16", device="npu", contiguous=True),
            _FakeTensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype="fp16", device="npu", contiguous=True),
            _FakeTensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype="bf16", device="cpu", contiguous=True),
            _FakeTensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype="bf16", device="npu", contiguous=False),
        ):
            before = w.transpose_calls
            fallback = resolve_fn(w, bad)
            self.assertEqual(w.transpose_calls, before + 1)
            self.assertEqual(fallback._rows, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    def test_prepack_cache_version_invalidation_and_context_bridge(self) -> None:
        captured: list[dict[str, object]] = []

        def fake_refill(owner, attr, new_tensor):
            existing = getattr(owner, attr, None)
            if existing is not None and existing.shape == new_tensor.shape and existing.dtype == new_tensor.dtype:
                existing.copy_(new_tensor)
            else:
                setattr(owner, attr, new_tensor)

        ctx_var: ContextVar[tuple[int, _FakeTensor] | None] = ContextVar("test_prepack", default=None)
        ns: dict[str, object] = {
            "Any": object,
            "Literal": {("decode", "spec", "prefill"): object},
            "torch": SimpleNamespace(Tensor=_FakeTensor, dtype=str),
            "refill_derived": fake_refill,
            "_PREPACKED_PLE_WEIGHTS": ctx_var,
            "ple_conv_prefill": lambda *a, **kw: captured.append({"mode": "prefill", "kw": kw}),
            "ple_conv_decode": lambda *a, **kw: captured.append({"mode": "decode", "kw": kw}),
            "ple_conv_spec": lambda *a, **kw: captured.append({"mode": "spec", "kw": kw}),
        }
        _compile_ast_nodes(PLE_PATH, ("_get_or_update_prepacked_ple_weights", "_ple_conv_ascend"), ns)
        get_or_update = ns["_get_or_update_prepacked_ple_weights"]
        ple_conv_ascend = ns["_ple_conv_ascend"]

        w = _FakeTensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="bf16", device="npu")
        layer = SimpleNamespace(conv1d=SimpleNamespace(weight=w))

        # 1st call populates cache (1 transpose)
        ck1, tap1 = get_or_update(layer, "bf16")
        self.assertEqual(w.transpose_calls, 1)
        self.assertEqual(tap1._rows, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])

        # 2nd call hits cache (0 extra transposes, identical tensor object/address)
        ck2, tap2 = get_or_update(layer, "bf16")
        self.assertIs(ck2, ck1)
        self.assertIs(tap2, tap1)
        self.assertEqual(w.transpose_calls, 1)

        # In-place RL/reload weight mutation bumps _version -> refreshes in place preserving tap1 identity!
        w.copy_(_FakeTensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype="bf16", device="npu"))
        _, tap3 = get_or_update(layer, "bf16")
        self.assertIs(tap3, tap1)
        self.assertEqual(w.transpose_calls, 2)
        self.assertEqual(tap3._rows, [[10.0, 30.0, 50.0], [20.0, 40.0, 60.0]])

        # ContextVar bridge passes weights_by_tap only when conv_weights matches
        tok = ctx_var.set((id(ck1), tap3))
        try:
            ple_conv_ascend(None, None, None, ck1, mode="prefill")
            ple_conv_ascend(None, None, None, _FakeTensor([[0.0, 0.0]]), mode="decode")
        finally:
            ctx_var.reset(tok)
        self.assertIs(captured[0]["kw"].get("weights_by_tap"), tap3)
        self.assertNotIn("weights_by_tap", captured[1]["kw"])

    def test_wrap_ple_short_conv_internal_format_guard_respects_flag(self) -> None:
        from functools import wraps as _wraps

        set_calls: list[bool] = []
        flag_box = [False]
        prev_box = [False]
        fake_vllm_fc = types.ModuleType("vllm.forward_context")
        fake_vllm_fc.get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
        fake_vllm_mamba = types.ModuleType("vllm.model_executor.layers.mamba.mamba_utils")
        fake_vllm_mamba.is_conv_state_dim_first = lambda: False
        fake_vllm_sc = types.ModuleType("vllm.v1.attention.backends.short_conv_attn")
        fake_vllm_sc.PleShortConvAttentionMetadata = type("PleShortConvAttentionMetadata", (), {})

        saved_mods = {k: sys.modules.get(k) for k in (
            "vllm",
            "vllm.forward_context",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.mamba",
            "vllm.model_executor.layers.mamba.mamba_utils",
            "vllm.v1",
            "vllm.v1.attention",
            "vllm.v1.attention.backends",
            "vllm.v1.attention.backends.short_conv_attn",
        )}
        try:
            for k in saved_mods:
                sys.modules[k] = types.ModuleType(k)
            sys.modules["vllm.forward_context"] = fake_vllm_fc
            sys.modules["vllm.model_executor.layers.mamba.mamba_utils"] = fake_vllm_mamba
            sys.modules["vllm.v1.attention.backends.short_conv_attn"] = fake_vllm_sc

            ns: dict[str, object] = {
                "Any": object,
                "Callable": object,
                "wraps": _wraps,
                "torch": SimpleNamespace(Tensor=_FakeTensor, compiler=SimpleNamespace(is_compiling=lambda: False)),
                "wait_for_kv_layer_from_connector": lambda _p: None,
                "ple_prepack_conv_weight": lambda: flag_box[0],
                "_get_allow_internal_format": lambda: prev_box[0],
                "_set_allow_internal_format": lambda v: set_calls.append(v),
                "_PREPACKED_PLE_WEIGHTS": ContextVar("test_wrap_prepack", default=None),
            }
            _compile_ast_nodes(PLE_PATH, ("_wrap_ple_short_conv",), ns)
            wrapped = ns["_wrap_ple_short_conv"](lambda *a, **kw: None)
            layer = SimpleNamespace(prefix="layers.0.ple")
            dummy = _FakeTensor([[1.0]])

            # Flag OFF + previous=False -> Stock parity (sets False then restores False)
            flag_box[0], prev_box[0] = False, False
            set_calls.clear()
            wrapped(layer, dummy, dummy, None)
            self.assertEqual(set_calls, [False, False])

            # Flag ON + previous=False -> skips redundant FFI calls
            flag_box[0], prev_box[0] = True, False
            set_calls.clear()
            wrapped(layer, dummy, dummy, None)
            self.assertEqual(set_calls, [])

            # Flag ON + previous=True -> disables then restores True
            flag_box[0], prev_box[0] = True, True
            set_calls.clear()
            wrapped(layer, dummy, dummy, None)
            self.assertEqual(set_calls, [False, True])
        finally:
            for k, old in saved_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


if __name__ == "__main__":
    unittest.main()
