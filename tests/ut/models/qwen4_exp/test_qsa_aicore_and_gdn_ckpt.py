# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-NPU equivalence and eligibility tests for AI Core QSA masking and GDN PD checkpoints."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch


def _make_pd_config(
    *,
    kv_role: str = "kv_producer",
    enforce_eager: bool = False,
    cudagraph_mode: object = None,
    kv_connector: str = "MooncakeConnectorV2",
    enable_prefix_caching: bool = True,
    extra_config: dict | None = None,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=kv_connector,
            kv_role=kv_role,
            kv_connector_extra_config={"prefill": {"tp_size": 1}, "decode": {"tp_size": 1}}
            if extra_config is None
            else extra_config,
        ),
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            prefix_cache_retention_interval=0,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
    )


class TestQSAAICoreAndGDNCheckpoint(unittest.TestCase):
    def test_remap_bf16_indexer_pages_where_equivalence(self) -> None:
        from vllm_ascend.models.qwen4_exp.lightning_indexer import _remap_bf16_indexer_pages

        raw = torch.empty((4, 64, 1, 128), dtype=torch.bfloat16)
        cache = raw[:, :32, :, :]
        block_table = torch.tensor([[-1, 0, 3, 4], [2, -5, 1, 99]], dtype=torch.int32)
        tables: dict = {}
        dense, remapped = _remap_bf16_indexer_pages(cache, block_table, tables)

        offsets = torch.arange(1, dtype=torch.int32)
        valid = (block_table >= 0) & (block_table < 4)
        expected = (block_table[..., None] * 2 + offsets).masked_fill_(~valid[..., None], -1).flatten(1)
        self.assertTrue(torch.equal(remapped, expected))
        self.assertEqual(remapped.dtype, torch.int32)
        self.assertEqual(tuple(dense.shape[1:]), (32, 1, 128))

    def test_where_replaces_masked_fill_with_nan_safety(self) -> None:
        result = torch.tensor([[[1.5, float("nan")]], [[2.5, -3.0]]], dtype=torch.bfloat16)
        positions = torch.tensor([-1, 5], dtype=torch.int64)
        ref = result.clone().masked_fill_(positions[:, None, None] < 0, 0)
        got = result.clone()
        got.copy_(torch.where(positions[:, None, None] < 0, got.new_zeros(()), got))
        self.assertTrue(torch.equal(got, ref))
        self.assertFalse(torch.isnan(got).any().item())

        slots = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        pos2 = torch.tensor([0, -1, 7, -1], dtype=torch.int64)
        self.assertTrue(torch.equal(torch.where(pos2 < 0, -1, slots), slots.masked_fill(pos2 < 0, -1)))

    def test_gdn_checkpoint_boundary_policy_matrix(self) -> None:
        from vllm.config import CUDAGraphMode
        from vllm_ascend.ops.gdn_checkpoint import _supports_checkpoint_boundary_policy

        self.assertTrue(_supports_checkpoint_boundary_policy(SimpleNamespace(kv_transfer_config=None)))
        self.assertTrue(_supports_checkpoint_boundary_policy(_make_pd_config(kv_role="kv_producer", enforce_eager=True)))
        self.assertTrue(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(kv_role="kv_producer", enforce_eager=False, cudagraph_mode=CUDAGraphMode.NONE)
            )
        )
        self.assertTrue(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(kv_role="kv_both", enforce_eager=False, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
            )
        )
        self.assertFalse(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(
                    kv_role="kv_consumer", enforce_eager=False, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
                )
            )
        )
        self.assertFalse(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(kv_role="kv_producer", enforce_eager=False, cudagraph_mode=CUDAGraphMode.FULL)
            )
        )
        self.assertFalse(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(kv_role="kv_producer", enforce_eager=False, cudagraph_mode=CUDAGraphMode.PIECEWISE)
            )
        )
        self.assertFalse(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(
                    kv_role="kv_producer", enforce_eager=True, extra_config={"prefill": {}, "decode": {}, "pool": "x"}
                )
            )
        )
        self.assertFalse(
            _supports_checkpoint_boundary_policy(
                _make_pd_config(kv_role="kv_producer", enforce_eager=True, enable_prefix_caching=False)
            )
        )

    def test_qsa_meta_dummy_padding_bounds_guard(self) -> None:
        from unittest.mock import patch
        from vllm_ascend.ops.triton.qwen4_exp import qsa_meta

        def _noop_kernel(*_a, **_kw):
            return None

        class _KernelStub:
            def __getitem__(self, _grid):
                return _noop_kernel

        def _run_case(live_val: int, num_tokens: int = 4):
            t2r = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
            lpos = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
            vblk = torch.zeros(num_tokens, dtype=torch.int32)
            smap = torch.zeros(num_tokens, dtype=torch.int64)
            meta = SimpleNamespace(
                num_actual_tokens=num_tokens,
                num_reqs=3,
                query_start_loc=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, live_val], dtype=torch.int32),
                seq_lens=torch.tensor([1, 1, 2], dtype=torch.int32),
                slot_mapping=smap.clone(),
                block_table_tensor=torch.zeros((3, 2), dtype=torch.int32),
            )
            with patch.object(qsa_meta, "_qsa_token_meta_kernel", _KernelStub()):
                return qsa_meta.build_qsa_metadata_npu_triton(
                    meta, t2r, lpos, vblk, smap, storage_block_size=16, compress_ratio=1
                )

        # In-bounds live=2 zeroes dummy tail [2:] and marks logical_positions -1.
        t2r_ok, lpos_ok, _, _ = _run_case(2)
        self.assertEqual(t2r_ok.tolist(), [1, 2, 0, 0])
        self.assertEqual(lpos_ok.tolist(), [10, 11, -1, -1])

        # Out-of-bounds live=-1 or live>=num_tokens must NOT corrupt buffers.
        t2r_neg, lpos_neg, _, _ = _run_case(-1)
        self.assertEqual(t2r_neg.tolist(), [1, 2, 3, 4])
        self.assertEqual(lpos_neg.tolist(), [10, 11, 12, 13])

        t2r_hi, lpos_hi, _, _ = _run_case(4)
        self.assertEqual(t2r_hi.tolist(), [1, 2, 3, 4])
        self.assertEqual(lpos_hi.tolist(), [10, 11, 12, 13])


if __name__ == "__main__":
    unittest.main()
