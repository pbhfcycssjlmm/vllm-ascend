# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU equivalence tests for the sort-free GDN spec/non-spec token partition.

The GDN attention builder partitions tokens into non-speculative vs speculative
groups. The legacy path used a stable argsort of a 0/1 mask (which falls back to
AI_CPU via aclnnSort even after a bool->float32 cast). The sort-free path uses
nonzero on the mask and its negation. These tests assert the two are exactly
equivalent on CPU across random masks and edge cases (including graph-padding
rows where count(False) != num_non_spec_tokens).
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

_BUILDER_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/gdn_attn_builder.py"


def _load_production_partition_fn():
    """Load _sort_free_binary_partition directly from gdn_attn_builder.py."""
    try:
        from vllm_ascend.attention.gdn_attn_builder import _sort_free_binary_partition

        return _sort_free_binary_partition
    except Exception:
        tree = ast.parse(_BUILDER_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_sort_free_binary_partition":
                future_ann = ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations", asname=None)],
                    level=0,
                )
                mod = ast.fix_missing_locations(ast.Module(body=[future_ann, node], type_ignores=[]))
                ns: dict = {"torch": torch}
                exec(compile(mod, str(_BUILDER_PATH), "exec"), ns)
                return ns["_sort_free_binary_partition"]
        raise AssertionError("_sort_free_binary_partition not found in gdn_attn_builder.py")


_sort_free_partition = _load_production_partition_fn()


def _reference_argsort_partition(mask: torch.Tensor, num_non_spec: int):
    # Mirrors _stable_argsort_for_npu: bool -> float32, stable argsort.
    index = torch.argsort(mask.to(torch.float32), stable=True)
    return index[:num_non_spec], index[num_non_spec:]


class TestSortFreePartitionEquivalence(unittest.TestCase):
    def _check(self, mask: torch.Tensor, num_non_spec: int) -> None:
        ref_ns, ref_s = _reference_argsort_partition(mask, num_non_spec)
        got_ns, got_s = _sort_free_partition(mask, num_non_spec)
        self.assertTrue(torch.equal(ref_ns, got_ns), f"non-spec mismatch: {ref_ns} vs {got_ns}")
        self.assertTrue(torch.equal(ref_s, got_s), f"spec mismatch: {ref_s} vs {got_s}")

    def test_random_masks_exact_count(self) -> None:
        # count(False) == num_non_spec (the normal, no-padding case).
        g = torch.Generator().manual_seed(20261229)
        for n in (1, 2, 7, 64, 640, 641, 2176, 8192):
            for _ in range(20):
                mask = torch.rand(n, generator=g) < 0.5
                num_non_spec = int((~mask).sum().item())
                self._check(mask, num_non_spec)

    def test_edge_cases(self) -> None:
        for n in (1, 8, 640):
            all_false = torch.zeros(n, dtype=torch.bool)
            all_true = torch.ones(n, dtype=torch.bool)
            self._check(all_false, n)          # all non-spec
            self._check(all_true, 0)           # all spec
            self._check(all_false, 0)          # num_non_spec=0 on all-False
            self._check(all_true, n)           # num_non_spec=n on all-True (padding-like)
        # empty mask
        empty = torch.zeros(0, dtype=torch.bool)
        self._check(empty, 0)

    def test_padding_count_mismatch(self) -> None:
        # graph-padding rows: count(False) != num_non_spec. Guarded split must
        # still match argsort slicing exactly.
        mask = torch.tensor([False, True, False, False, True, False, True, True])
        for num_non_spec in range(0, len(mask) + 1):
            self._check(mask, num_non_spec)

    def test_single_block_boundary(self) -> None:
        # 640-token block boundary (GDN chunk): just below / at / above.
        g = torch.Generator().manual_seed(7)
        for n in (639, 640, 641, 1280, 1281):
            mask = torch.rand(n, generator=g) < 0.3
            num_non_spec = int((~mask).sum().item())
            self._check(mask, num_non_spec)
            # also force a mismatched count to exercise the guard
            self._check(mask, max(0, num_non_spec - 1))
            self._check(mask, min(n, num_non_spec + 1))

    def test_int_mask_safety_and_builder_wiring(self) -> None:
        # Even if a caller passes a 0/1 integer mask, _sort_free_binary_partition
        # converts to bool before negation rather than bitwise-negating ints.
        bool_mask = torch.tensor([False, True, False, True, False])
        int_mask = bool_mask.to(torch.int64)
        ref_ns, ref_s = _reference_argsort_partition(bool_mask, 3)
        got_ns, got_s = _sort_free_partition(int_mask, 3)
        self.assertTrue(torch.equal(ref_ns, got_ns))
        self.assertTrue(torch.equal(ref_s, got_s))

        src = _BUILDER_PATH.read_text(encoding="utf-8")
        self.assertIn("_sort_free_binary_partition(", src)
        self.assertNotIn("_stable_argsort_for_npu(spec_token_masks)", src)
        self.assertIn("as_tuple=True", src)
        self.assertIn("spec_token_masks_cpu", src)
        self.assertIn("device=query_start_loc.device", src)
        self.assertIn("non_blocking=True", src)

    def test_fast_path_skips_torch_cat_and_padding_uses_fallback(self) -> None:
        mask = torch.tensor([False, True, False, True, False, True])
        # Regular non-padded step: count(False) == num_non_spec -> zero-copy fast path.
        with patch.object(torch, "cat", wraps=torch.cat) as mock_cat:
            got_ns, got_s = _sort_free_partition(mask, 3)
            mock_cat.assert_not_called()
        ref_ns, ref_s = _reference_argsort_partition(mask, 3)
        self.assertTrue(torch.equal(ref_ns, got_ns))
        self.assertTrue(torch.equal(ref_s, got_s))

        # Graph-padding mismatch: count(False) != num_non_spec -> concatenated fallback.
        with patch.object(torch, "cat", wraps=torch.cat) as mock_cat:
            got_ns_pad, got_s_pad = _sort_free_partition(mask, 4)
            mock_cat.assert_called_once()
        ref_ns_pad, ref_s_pad = _reference_argsort_partition(mask, 4)
        self.assertTrue(torch.equal(ref_ns_pad, got_ns_pad))
        self.assertTrue(torch.equal(ref_s_pad, got_s_pad))

    def test_single_non_blocking_copy_to_target_device(self) -> None:
        mask = torch.tensor([False, True, False, True, False, True], dtype=torch.bool)
        target_device = torch.device("meta")
        orig_cat = torch.cat
        to_calls: list = []

        class _SpyTensor:
            def __init__(self, inner: torch.Tensor) -> None:
                self._inner = inner
                self.device = inner.device

            def to(self, *args, **kwargs) -> torch.Tensor:
                to_calls.append((kwargs.get("device"), kwargs.get("non_blocking")))
                return self._inner.to(*args, **kwargs)

        with patch.object(
            torch,
            "cat",
            side_effect=lambda tensors, *args, **kwargs: _SpyTensor(orig_cat(tensors, *args, **kwargs)),
        ):
            got_ns, got_s = _sort_free_partition(mask, 3, device=target_device)

        self.assertEqual(to_calls, [(target_device, True)])
        self.assertEqual(got_ns.device, target_device)
        self.assertEqual(got_s.device, target_device)
        self.assertEqual(got_ns.shape, (3,))
        self.assertEqual(got_s.shape, (3,))
        self.assertEqual(got_ns.dtype, torch.int64)
        self.assertEqual(got_s.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
