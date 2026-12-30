# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU pure-stdlib unit tests for the 4 harvested Team B lossless engine patches."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[4]
OPT_CONFIG_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "opt_config.py"
MANIFEST_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "FEATURE_LIFECYCLE.json"
STATIC_KERNEL_PATH = REPO_ROOT / "vllm_ascend" / "compilation" / "static_kernel.py"
WORKER_PATH = REPO_ROOT / "vllm_ascend" / "worker" / "worker.py"
ATTENTION_DISPATCH_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "attention_dispatch.py"
PLE_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "ple.py"
QSA_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "qsa.py"
INPUT_ADAPTER_PATH = REPO_ROOT / "vllm_ascend" / "models" / "qwen4_exp" / "input_adapter.py"
PATCH_GREEDY_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "worker" / "patch_greedy_sampler.py"
PATCH_WORKER_INIT_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "worker" / "__init__.py"


def _ensure_pkg_stubs() -> None:
    for pkg in (
        "vllm_ascend",
        "vllm_ascend.models",
        "vllm_ascend.models.qwen4_exp",
        "vllm_ascend.patch",
        "vllm_ascend.patch.worker",
    ):
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(REPO_ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = stub


def _load_module_direct(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_opt_config():
    _ensure_pkg_stubs()
    return _load_module_direct("vllm_ascend.models.qwen4_exp.opt_config", OPT_CONFIG_PATH)


def _load_patch_greedy():
    _load_opt_config()
    return _load_module_direct("vllm_ascend.patch.worker.patch_greedy_sampler", PATCH_GREEDY_PATH)


class _MiniArray:
    """Minimal numpy-like 1D array for pure-stdlib zero-card tests."""

    def __init__(self, data: list[float]) -> None:
        self._data = list(data)
        self.size = len(self._data)

    def __getitem__(self, idx):
        if isinstance(idx, _MiniArray):
            return _MiniArray([self._data[int(i)] for i in idx._data])
        if isinstance(idx, (list, tuple)):
            return _MiniArray([self._data[int(i)] for i in idx])
        return self._data[idx]

    def __ne__(self, other: float):
        return _MiniArray([float(v != other) for v in self._data])

    def any(self) -> bool:
        return any(bool(v) for v in self._data)


class TestTeamBRegistryAndHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.opt = _load_opt_config()
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_four_flags_registered_default_off_and_compile_factor_split(self) -> None:
        keys = (
            "static_kernel_freeze",
            "qsa_union_zero_d2h",
            "greedy_sampler_fastpath",
            "qsa_presplit_mrope",
            "ple_aicore_argsort",
        )
        for key in keys:
            self.assertIn(key, self.opt.FEATURE_REGISTRY)
            self.assertIn(key, self.manifest["features"])
            self.assertFalse(self.opt.is_enabled(key, env={}))

        # Runtime-only flags must not perturb torch_compile_cache; presplit MRoPE must.
        self.assertEqual(
            self.opt.active_compile_factors(
                {
                    "VLLM_ASCEND_STATIC_KERNEL_FREEZE": "1",
                    "VLLM_ASCEND_QSA_UNION_ZERO_D2H": "1",
                    "VLLM_ASCEND_GREEDY_SAMPLER_FASTPATH": "1",
                    "VLLM_ASCEND_PLE_AICORE_ARGSORT": "1",
                }
            ),
            {},
        )
        self.assertEqual(
            self.opt.active_compile_factors({"VLLM_ASCEND_QSA_PRESPLIT_MROPE": "1"}),
            {"qsa_presplit_mrope": "1"},
        )

    def test_py_compile_and_no_runtime_chip_string_branching(self) -> None:
        touched = (
            OPT_CONFIG_PATH,
            STATIC_KERNEL_PATH,
            WORKER_PATH,
            ATTENTION_DISPATCH_PATH,
            PLE_PATH,
            QSA_PATH,
            INPUT_ADAPTER_PATH,
            PATCH_GREEDY_PATH,
            PATCH_WORKER_INIT_PATH,
            REPO_ROOT / "vllm_ascend" / "envs.py",
        )
        for path in touched:
            py_compile.compile(str(path), doraise=True)

        # Ensure new patch_greedy_sampler.py has zero chip-name strings or op-wiki mentions.
        greedy_src = PATCH_GREEDY_PATH.read_text(encoding="utf-8")
        for forbidden in ("910B", "910C", "950", "310P", "op-wiki", "/Users/"):
            self.assertNotIn(forbidden, greedy_src)


class TestStaticKernelBlacklistAndFreeze(unittest.TestCase):
    def test_blacklist_default_vs_opt_in_and_freeze_idempotency(self) -> None:
        opt = _load_opt_config()
        tree = ast.parse(STATIC_KERNEL_PATH.read_text(encoding="utf-8"), filename=str(STATIC_KERNEL_PATH))
        wanted_assigns = {"STATIC_KERNEL_BLACKLIST", "QWEN4_STATIC_KERNEL_VARLEN_BLACKLIST"}
        wanted_funcs = {
            "get_static_kernel_blacklist",
            "register_static_kernel_blacklist",
            "_noop_run_eagerly_compile",
            "freeze_runtime_static_kernel_compilation",
        }
        nodes = [
            n
            for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in wanted_funcs)
        ]
        sub_mod = ast.Module(body=nodes, type_ignores=[])
        ast.fix_missing_locations(sub_mod)
        ns: dict[str, object] = {
            "static_kernel_freeze": opt.static_kernel_freeze,
            "logger": SimpleNamespace(info=lambda *_a, **_kw: None),
        }
        exec(compile(sub_mod, str(STATIC_KERNEL_PATH), "exec"), ns)

        with patch.dict(os.environ, {}, clear=True):
            default_bl = ns["get_static_kernel_blacklist"]()
            self.assertNotIn("ChunkGatedDeltaRule", default_bl)
            self.assertNotIn("UnionSparseGen", default_bl)

        with patch.dict(os.environ, {"VLLM_ASCEND_STATIC_KERNEL_FREEZE": "1"}, clear=True):
            opt_bl = ns["get_static_kernel_blacklist"]()
            for op in ("ChunkGatedDeltaRule", "ChunkFwdH", "ChunkFwdO", "UnionSparseGen"):
                self.assertIn(op, opt_bl)

        # Verify freeze_runtime_static_kernel_compilation replaces AclGraph.run_eagerly_compile idempotently.
        calls: list[str] = []

        class _FakeAclGraph:
            def run_eagerly_compile(self, *args, **kwargs):
                calls.append("compiled")

        fake_mod = types.ModuleType("npugraph_ex._acl_concrete_graph.acl_graph")
        fake_mod.AclGraph = _FakeAclGraph
        with patch.dict(
            sys.modules,
            {
                "npugraph_ex": types.ModuleType("npugraph_ex"),
                "npugraph_ex._acl_concrete_graph": types.ModuleType("npugraph_ex._acl_concrete_graph"),
                "npugraph_ex._acl_concrete_graph.acl_graph": fake_mod,
            },
        ):
            self.assertTrue(ns["freeze_runtime_static_kernel_compilation"]())
            self.assertTrue(ns["freeze_runtime_static_kernel_compilation"]())
            _FakeAclGraph().run_eagerly_compile()
            self.assertEqual(calls, [])


class TestGreedySamplerAndRejectionFastpath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_patch_greedy()

    def test_greedy_rejection_verify_reference_exact_cases(self) -> None:
        # Req 0: 2 draft tokens, both accepted -> emits [10, 20, 30] (bonus 30), num=3
        # Req 1: 2 draft tokens, first accepted, second rejected -> emits [40, 55], num=2
        # Req 2: 2 draft tokens, first rejected -> emits [70], num=1
        # Req 3: 2 draft tokens, negative sentinel draft -> emits [80], num=1
        # Req 4: 0 draft tokens (1 token prefill) -> emits [90], num=1
        # Req 5: 0 tokens -> num=0
        target_argmax = [10, 20, 30, 40, 55, 60, 70, 71, 72, 80, 81, 82, 90]
        draft_sampled = [0, 10, 20, 0, 40, 99, 0, 99, 71, 0, -1, 81, 0]
        cu_num_logits = [0, 3, 6, 9, 12, 13, 13]
        sampled, num_sampled = self.mod.greedy_rejection_verify_reference(
            target_argmax, draft_sampled, cu_num_logits, num_speculative_steps=2
        )
        self.assertEqual(num_sampled, [3, 2, 1, 1, 1, 0])
        self.assertEqual(sampled[0][:3], [10, 20, 30])
        self.assertEqual(sampled[1][:2], [40, 55])
        self.assertEqual(sampled[2][:1], [70])
        self.assertEqual(sampled[3][:1], [80])
        self.assertEqual(sampled[4][:1], [90])

    def test_eligibility_guards_reject_nonzero_nan_and_probabilistic_options(self) -> None:
        temps_zero = _MiniArray([0.0, 0.0, 0.0])
        temps_mixed = _MiniArray([0.0, 0.7, 0.0])
        temps_nan = _MiniArray([0.0, float("nan"), 0.0])
        idx = _MiniArray([0, 1, 2])
        empty_idx = _MiniArray([])

        self.assertTrue(
            self.mod.can_use_greedy_sampler_fastpath(temps_zero, idx, top_k=None, top_p=None, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_mixed, idx, top_k=None, top_p=None, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_nan, idx, top_k=None, top_p=None, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_zero, empty_idx, top_k=None, top_p=None, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_zero, idx, top_k=5, top_p=None, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_zero, idx, top_k=None, top_p=0.9, use_fused_sampler=False)
        )
        self.assertFalse(
            self.mod.can_use_greedy_sampler_fastpath(temps_zero, idx, top_k=None, top_p=None, use_fused_sampler=True)
        )

        def _make_rej(temps):
            return SimpleNamespace(
                use_block_verification=False,
                synthetic_conditional_rates=None,
                watermark_key=None,
                fly_window_size=0,
                sampler=SimpleNamespace(sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=temps))),
            )

        rej = _make_rej(temps_zero)
        self.assertTrue(self.mod.can_use_greedy_rejection_fastpath(rej, None, idx, enable_entropy_verify=False))
        self.assertFalse(self.mod.can_use_greedy_rejection_fastpath(rej, "draft", idx, enable_entropy_verify=False))
        self.assertFalse(self.mod.can_use_greedy_rejection_fastpath(rej, None, idx, enable_entropy_verify=True))
        rej.use_block_verification = True
        self.assertFalse(self.mod.can_use_greedy_rejection_fastpath(rej, None, idx, enable_entropy_verify=False))
        rej.use_block_verification = False
        rej.fly_window_size = 4
        self.assertFalse(self.mod.can_use_greedy_rejection_fastpath(rej, None, idx, enable_entropy_verify=False))

    def test_apply_patch_idempotent_default_off_and_opt_in_fastpath(self) -> None:
        calls: list[str] = []

        class _FakeSampler:
            def __init__(self, temps) -> None:
                self.sampling_states = SimpleNamespace(temperature=SimpleNamespace(np=temps))
                self.trace_replay_state = SimpleNamespace(
                    apply_trace_to_verified=lambda *a: calls.append("trace_replay")
                )

            def apply_sampling_params(self, logits, *args):
                calls.append("apply_params")
                return logits

            def _sample_random(self, processed_logits, *args, **kwargs):
                calls.append("orig_sample")
                return "orig_toks", processed_logits

        class _FakeRej:
            def __init__(self, sampler) -> None:
                self.sampler = sampler
                self.num_speculative_steps = 2
                self.use_block_verification = False
                self.synthetic_conditional_rates = None
                self.watermark_key = None
                self.fly_window_size = 0

            def _verify(self, logits, *args):
                calls.append("orig_verify")
                return logits, "orig_s", "orig_n"

        self.assertTrue(
            self.mod.apply_greedy_sampler_patch(
                _FakeSampler,
                _FakeRej,
                argmax_fn=lambda logits: (calls.append("fast_argmax") or "fast_toks"),
                verify_fn=lambda *a: (calls.append("fast_verify") or ("fast_s", "fast_n")),
                entropy_verify_fn=lambda: False,
            )
        )
        # Idempotent second call
        self.assertTrue(self.mod.apply_greedy_sampler_patch(_FakeSampler, _FakeRej))

        s = _FakeSampler(_MiniArray([0.0, 0.0]))
        r = _FakeRej(s)
        idx = _MiniArray([0, 1])

        # Default OFF -> original paths only (both 7-arg upstream and 8-arg signatures)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(s._sample_random("L", None, idx, None, None, None, False), ("orig_toks", "L"))
            self.assertEqual(s._sample_random("L", None, idx, None, None, None, False, False), ("orig_toks", "L"))
            self.assertEqual(r._verify("L", None, "D", None, "C", None, idx, None, None, None), ("L", "orig_s", "orig_n"))
        self.assertEqual(calls, ["orig_sample", "orig_sample", "orig_verify"])

        # Opt-in ON -> fastpaths + trace_replay_state (7-arg, 8-arg, and fused=True fallback)
        calls.clear()
        with patch.dict(os.environ, {"VLLM_ASCEND_GREEDY_SAMPLER_FASTPATH": "1"}, clear=True):
            self.assertEqual(s._sample_random("L", None, idx, None, None, None, False), ("fast_toks", "L"))
            self.assertEqual(s._sample_random("L", None, idx, None, None, None, False, False), ("fast_toks", "L"))
            self.assertEqual(s._sample_random("L", None, idx, None, None, None, True), ("orig_toks", "L"))
            self.assertEqual(
                s._sample_random("L", None, idx, None, None, None, use_fused_sampler=True), ("orig_toks", "L")
            )
            self.assertEqual(r._verify("L", None, "D", None, "C", None, idx, None, None, None), ("L", "fast_s", "fast_n"))
        self.assertEqual(
            calls,
            ["fast_argmax", "fast_argmax", "orig_sample", "orig_sample", "apply_params", "fast_verify", "trace_replay"],
        )


class TestQsaUnionZeroD2HAndPresplitMropeAst(unittest.TestCase):
    def test_prepare_qsa_union_batches_zero_d2h_and_pinned_h2d(self) -> None:
        d2h_calls: list[str] = []
        pinned_calls: list[tuple[bool, bool]] = []

        class _FakeTensor:
            def __init__(self, data, device="npu", dtype="int32", pin_memory=False) -> None:
                self._data = list(data)
                self.device = SimpleNamespace(type=device)
                self.dtype = dtype
                self.shape = (len(self._data),)
                self.pin_memory = pin_memory

            def numel(self) -> int:
                return len(self._data)

            def __getitem__(self, item):
                if isinstance(item, slice):
                    return _FakeTensor(
                        self._data[item],
                        device=self.device.type,
                        dtype=self.dtype,
                        pin_memory=self.pin_memory,
                    )
                if isinstance(item, list):
                    return _FakeTensor(
                        [self._data[i] for i in item],
                        device=self.device.type,
                        dtype=self.dtype,
                        pin_memory=self.pin_memory,
                    )
                return self._data[item]

            def index_select(self, _dim, idx):
                return _FakeTensor([self._data[i] for i in idx._data], device=self.device.type, dtype=self.dtype)

            def to(self, device=None, dtype=None, non_blocking=False):
                target_dev = device.type if hasattr(device, "type") else (device or self.device.type)
                if self.device.type == "npu" and target_dev == "cpu":
                    d2h_calls.append("d2h")
                if self.device.type == "cpu" and target_dev == "npu":
                    pinned_calls.append((self.pin_memory, bool(non_blocking)))
                return _FakeTensor(self._data, device=target_dev, dtype=dtype or self.dtype)

            def contiguous(self):
                return self

            def diff(self):
                return _FakeTensor([b - a for a, b in zip(self._data, self._data[1:])], device=self.device.type)

            def tolist(self):
                return list(self._data)

            def view(self, *_args):
                return self

            def copy_(self, _other):
                return self

            def zero_(self):
                return self

            def fill_(self, _val):
                return self

        pinned_allocs: list[int] = []

        class _FakeTorch:
            int32 = "int32"
            int64 = "int64"
            Tensor = _FakeTensor

            @staticmethod
            def tensor(values, dtype="int64", device="cpu", pin_memory=False):
                dev = device.type if hasattr(device, "type") else device
                return _FakeTensor(values, device=dev, dtype=dtype, pin_memory=pin_memory)

            @staticmethod
            def empty(size, dtype="int32", device="cpu", pin_memory=False):
                dev = device.type if hasattr(device, "type") else device
                if pin_memory:
                    pinned_allocs.append(size)
                return _FakeTensor([0] * size, device=dev, dtype=dtype, pin_memory=pin_memory)

        tree = ast.parse(ATTENTION_DISPATCH_PATH.read_text(encoding="utf-8"), filename=str(ATTENTION_DISPATCH_PATH))
        wanted_assigns = {
            "_UNION_STAGING_RING_SIZE",
            "_UNION_STAGING_MIN_ELEMS",
            "_UNION_STAGING_RING",
        }
        wanted_classes = {"UnionStagingRingBuffer"}
        wanted_funcs = {"prepare_qsa_union_batches"}
        nodes = [
            n
            for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in n.targets))
            or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id in wanted_assigns)
            or (isinstance(n, ast.ClassDef) and n.name in wanted_classes)
            or (isinstance(n, ast.FunctionDef) and n.name in wanted_funcs)
        ]
        sub_mod = ast.Module(body=nodes, type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        ns: dict[str, object] = {
            "Any": object,
            "torch": _FakeTorch,
            "QSARequestPlan": SimpleNamespace,
            "QSAUnionPreparedBatch": lambda **kw: SimpleNamespace(**kw),
            "replace": lambda plan, **kw: SimpleNamespace(union_batches=plan.union_batches, **kw),
            "_union_metadata_tensor": lambda vals, dtype, device: _FakeTensor(vals, device=device.type, dtype=dtype),
        }
        exec(compile(sub_mod, str(ATTENTION_DISPATCH_PATH), "exec"), ns)
        prep_fn = ns["prepare_qsa_union_batches"]
        ring_cls = ns["UnionStagingRingBuffer"]
        default_ring = ns["_UNION_STAGING_RING"]

        plan = SimpleNamespace(
            union_batches=(
                SimpleNamespace(request_indices=(0, 2), query_starts=(0, 4, 8), query_start=0, query_end=8),
            )
        )
        seq_npu = _FakeTensor([100, 200, 300], device="npu")
        seq_cpu = _FakeTensor([100, 200, 300], device="cpu")
        bt = _FakeTensor([1, 2, 3], device="npu")

        capturing = {"flag": False}
        events_created: list[object] = []

        class _FakeEvent:
            def __init__(self) -> None:
                self.records: list[object] = []
                self.syncs = 0
                events_created.append(self)

            def record(self, stream=None) -> None:
                self.records.append(stream)

            def synchronize(self) -> None:
                self.syncs += 1

        _FakeTorch.npu = SimpleNamespace(
            Event=_FakeEvent,
            current_stream=lambda: "stream0",
            is_current_stream_capturing=lambda: capturing["flag"],
        )

        # Stock default: D2H occurs, non-pinned blocking H2D, ring stays untouched
        out_stock = prep_fn(plan, seq_npu, bt, candidate_slots=64)
        self.assertEqual(len(d2h_calls), 1)
        self.assertEqual(pinned_calls, [(False, False)])
        self.assertEqual(pinned_allocs, [])
        self.assertEqual(out_stock.prepared_union_batches[0].seq_lens_cpu.tolist(), [100, 300])

        # Opt-in Zero-D2H + 4-slot pinned ring async H2D: 6 calls only allocate 4 ring slots
        d2h_calls.clear()
        pinned_calls.clear()
        for _ in range(6):
            out_opt = prep_fn(plan, seq_npu, bt, candidate_slots=64, seq_lens_cpu=seq_cpu, use_pinned_h2d=True)
        self.assertEqual(d2h_calls, [])
        self.assertEqual(pinned_calls, [(True, True)] * 6)
        self.assertEqual(pinned_allocs, [32768] * 4)
        self.assertEqual(out_opt.prepared_union_batches[0].seq_lens_cpu.tolist(), [100, 300])

        # Oversized request grows its ring slot cleanly
        big = default_ring.acquire(40000, SimpleNamespace(type="npu"))
        self.assertEqual(big.numel(), 40000)
        self.assertTrue(big.pin_memory)
        self.assertEqual(pinned_allocs[-1], 40000)

        # >4 union batches in a single step expand capacity without intra-step wrap or cursor reset
        ring = ring_cls(num_slots=4, min_elems=16)
        npu_dev = SimpleNamespace(type="npu")
        ring.ensure_capacity(2)
        s1 = [ring.acquire(16, npu_dev) for _ in range(2)]
        self.assertEqual(ring._cursor, 2)
        ring.ensure_capacity(2)
        s2 = [ring.acquire(16, npu_dev) for _ in range(2)]
        self.assertEqual(ring._cursor, 0)
        self.assertTrue({id(t) for t in s1}.isdisjoint({id(t) for t in s2}))

        many_plan = SimpleNamespace(
            union_batches=tuple(
                SimpleNamespace(request_indices=(0,), query_starts=(0, 2), query_start=0, query_end=2)
                for _ in range(6)
            )
        )
        out_many = prep_fn(
            many_plan,
            seq_npu,
            bt,
            candidate_slots=64,
            seq_lens_cpu=seq_cpu,
            use_pinned_h2d=True,
            staging_ring=ring,
        )
        self.assertEqual(len(out_many.prepared_union_batches), 6)
        self.assertEqual(ring._num_slots, 6)
        self.assertEqual(len(ring._slots), 6)
        self.assertEqual(len(ring._events), 6)

        # Per-slot NPU Event sync on wrap + skip during stream capture
        events_created.clear()
        ev_ring = ring_cls(num_slots=2, min_elems=16)
        self.assertTrue(ev_ring.acquire(16, npu_dev) is not None)
        self.assertTrue(ev_ring.prepare_async_copy(npu_dev))
        ev_ring.record(npu_dev)
        ev_ring.acquire(16, npu_dev)
        self.assertTrue(ev_ring.prepare_async_copy(npu_dev))
        ev_ring.record(npu_dev)
        self.assertEqual(len(events_created), 2)
        self.assertEqual(events_created[0].records, ["stream0"])
        self.assertEqual(events_created[0].syncs, 0)

        ev_ring.acquire(16, npu_dev)
        self.assertEqual(events_created[0].syncs, 1)
        self.assertTrue(ev_ring.prepare_async_copy(npu_dev))
        ev_ring.record(npu_dev)
        self.assertEqual(len(events_created[0].records), 2)

        capturing["flag"] = True
        ev_ring.acquire(16, npu_dev)
        self.assertTrue(ev_ring.prepare_async_copy(npu_dev))
        ev_ring.record(npu_dev)
        self.assertEqual(events_created[1].syncs, 0)
        self.assertEqual(len(events_created[1].records), 1)

        # Event creation failure outside capture must fall back to blocking H2D copy
        capturing["flag"] = False

        def _broken_event():
            raise RuntimeError("NPU event allocation failed")

        _FakeTorch.npu = SimpleNamespace(
            Event=_broken_event,
            current_stream=lambda: "stream0",
            is_current_stream_capturing=lambda: False,
        )
        pinned_calls.clear()
        broken_ring = ring_cls(num_slots=2, min_elems=16)
        for _ in range(3):
            prep_fn(
                plan,
                seq_npu,
                bt,
                candidate_slots=64,
                seq_lens_cpu=seq_cpu,
                use_pinned_h2d=True,
                staging_ring=broken_ring,
            )
        self.assertEqual(pinned_calls, [(True, False)] * 3)
        self.assertEqual(broken_ring._pending, [False, False])
        self.assertEqual(broken_ring._events, [None, None])

    def test_qsa_and_worker_and_input_adapter_wire_opt_in_guards(self) -> None:
        qsa_src = QSA_PATH.read_text(encoding="utf-8")
        self.assertIn("qsa_union_zero_d2h()", qsa_src)
        self.assertIn("use_pinned_h2d=use_zero_d2h", qsa_src)

        worker_src = WORKER_PATH.read_text(encoding="utf-8")
        self.assertIn("if static_kernel_freeze():", worker_src)
        self.assertIn("register_static_kernel_blacklist()", worker_src)
        self.assertIn("freeze_runtime_static_kernel_compilation()", worker_src)

        ia_src = INPUT_ADAPTER_PATH.read_text(encoding="utf-8")
        self.assertIn("use_presplit = qsa_presplit_mrope()", ia_src)
        self.assertIn("if self._prepared_cos is not None and self._prepared_sin is not None:", ia_src)
        self.assertIn("cos if cos.is_contiguous() else cos.contiguous()", ia_src)
        self.assertIn("if pending_gathered is not None:", ia_src)

        ple_src = PLE_PATH.read_text(encoding="utf-8")
        self.assertIn("_patch_ple_argsort_aicore()", ple_src)
        self.assertIn("def _cast_ple_argsort_for_aicore(", ple_src)
        ple_added = ple_src[ple_src.index("def _cast_ple_argsort_for_aicore(") :]
        for forbidden in ("910B", "910C", "950", "310P", "op-wiki", "/Users/"):
            self.assertNotIn(forbidden, ple_added)
        for forbidden in ("op-wiki", "/Users/"):
            self.assertNotIn(forbidden, ple_src)
            self.assertNotIn(forbidden, ATTENTION_DISPATCH_PATH.read_text(encoding="utf-8"))


class TestPleAiCoreArgsortAst(unittest.TestCase):
    def test_ple_argsort_default_off_opt_in_cast_and_exception_restore(self) -> None:
        from functools import wraps

        opt = _load_opt_config()
        recorded: list[tuple[str, str, bool]] = []

        class _FakeTensor:
            def __init__(self, device: str, dtype: str) -> None:
                self.device = SimpleNamespace(type=device)
                self.dtype = dtype

            def to(self, dtype: str):
                return _FakeTensor(self.device.type, dtype)

        class _FakeTorch:
            int64 = "int64"
            int32 = "int32"
            bool = "bool"
            float32 = "float32"
            Tensor = _FakeTensor

            @staticmethod
            def argsort(inp, dim=-1, descending=False, stable=False):
                recorded.append((inp.device.type, inp.dtype, bool(stable)))
                return inp

        class _FakeBuilder:
            def build(self, tensor, *, stable=True, positional=False, boom=False):
                if boom:
                    _FakeTorch.argsort(tensor, stable=stable)
                    raise RuntimeError("boom")
                if positional:
                    return _FakeTorch.argsort(tensor, -1, False, stable)
                return _FakeTorch.argsort(tensor, stable=stable)

        tree = ast.parse(PLE_PATH.read_text(encoding="utf-8"), filename=str(PLE_PATH))
        wanted = {"_cast_ple_argsort_for_aicore", "_patch_ple_argsort_aicore"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        sub_mod = ast.Module(body=nodes, type_ignores=[])
        ast.fix_missing_locations(sub_mod)

        ns: dict[str, object] = {
            "Any": object,
            "Callable": object,
            "wraps": wraps,
            "torch": _FakeTorch,
            "ple_aicore_argsort": opt.ple_aicore_argsort,
            "PleShortConvAttentionMetadataBuilder": _FakeBuilder,
        }
        exec(compile(sub_mod, str(PLE_PATH), "exec"), ns)

        patch_fn = ns["_patch_ple_argsort_aicore"]
        patch_fn(_FakeBuilder)
        patch_fn(_FakeBuilder)  # idempotent
        builder = _FakeBuilder()
        orig_argsort = _FakeTorch.argsort

        # Default OFF: zero patching, original dtypes preserved
        with patch.dict(os.environ, {}, clear=True):
            builder.build(_FakeTensor("npu", "int64"), stable=True)
            builder.build(_FakeTensor("npu", "bool"), stable=True)
        self.assertEqual(recorded, [("npu", "int64", True), ("npu", "bool", True)])
        self.assertIs(_FakeTorch.argsort, orig_argsort)

        # Opt-in ON: NPU int64/int32/bool stable=True -> float32 (kw + positional);
        # unstable, CPU, or already float32 remain untouched
        recorded.clear()
        with patch.dict(os.environ, {"VLLM_ASCEND_PLE_AICORE_ARGSORT": "1"}, clear=True):
            builder.build(_FakeTensor("npu", "int64"), stable=True)
            builder.build(_FakeTensor("npu", "int32"), stable=True, positional=True)
            builder.build(_FakeTensor("npu", "bool"), stable=True)
            builder.build(_FakeTensor("npu", "int64"), stable=False)
            builder.build(_FakeTensor("cpu", "int64"), stable=True)
            builder.build(_FakeTensor("npu", "float32"), stable=True)
            with self.assertRaises(RuntimeError):
                builder.build(_FakeTensor("npu", "int64"), stable=True, boom=True)
        self.assertEqual(
            recorded,
            [
                ("npu", "float32", True),
                ("npu", "float32", True),
                ("npu", "float32", True),
                ("npu", "int64", False),
                ("cpu", "int64", True),
                ("npu", "float32", True),
                ("npu", "float32", True),
            ],
        )
        self.assertIs(_FakeTorch.argsort, orig_argsort)


if __name__ == "__main__":
    unittest.main()
