# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in Ascend-native Triton QSA metadata preparation kernels."""

from __future__ import annotations

import logging
import math

import torch
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.triton_utils import tl, triton

logger = logging.getLogger(__name__)
_LOGGED_HIT = False
_WORK_ENDS_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


@triton.jit(
    do_not_specialize=[
        "block_table_stride_0",
        "block_table_stride_1",
        "num_reqs",
        "num_tokens",
        "num_block_table_columns",
        "num_search_steps",
    ]
)
def _qsa_token_meta_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    block_table_stride_0,
    block_table_stride_1,
    num_reqs,
    num_tokens,
    num_block_table_columns,
    num_search_steps,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    has_block_table_cols: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_mapped_tokens = tl.load(query_start_loc_ptr + num_reqs)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    store_mask = token_idx < num_tokens
    mapped = token_idx < num_mapped_tokens
    search_token_idx = tl.minimum(token_idx, tl.maximum(num_mapped_tokens - 1, 0))
    request_idx = tl.zeros((TOKEN_BLOCK_SIZE,), dtype=tl.int32)
    for step in tl.range(0, num_search_steps):
        candidate = request_idx + (1 << (num_search_steps - step - 1))
        valid_candidate = candidate < num_reqs
        candidate_start = tl.load(
            query_start_loc_ptr + candidate,
            mask=valid_candidate,
            other=num_mapped_tokens + 1,
        )
        request_idx = tl.where(valid_candidate & (candidate_start <= search_token_idx), candidate, request_idx)
    query_start = tl.load(query_start_loc_ptr + request_idx, mask=mapped, other=0)
    query_end = tl.load(query_start_loc_ptr + request_idx + 1, mask=mapped, other=0)
    seq_len = tl.load(seq_lens_ptr + request_idx, mask=mapped, other=0)
    logical_position = tl.where(mapped, seq_len - (query_end - query_start) + token_idx - query_start, -1)
    tl.store(token_to_req_ptr + token_idx, tl.where(mapped, request_idx, 0), mask=store_mask)
    tl.store(logical_positions_ptr + token_idx, logical_position.to(tl.int64), mask=store_mask)
    visible_blocks = tl.maximum(
        0,
        tl.minimum((logical_position + 1) // compress_ratio, seq_len // compress_ratio),
    ).to(tl.int32)
    tl.store(visible_blocks_ptr + token_idx, visible_blocks, mask=store_mask)
    if circular_buffer_size > 0:
        if has_block_table_cols:
            valid = mapped & (logical_position >= 0) & (token_idx + circular_buffer_size >= query_end)
            physical_block = tl.load(
                block_table_ptr + request_idx.to(tl.int64) * block_table_stride_0,
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid = valid & (physical_block > 0)
            slot = physical_block * circular_buffer_size + (logical_position.to(tl.int64) % circular_buffer_size)
            tl.store(slot_mapping_ptr + token_idx, tl.where(valid, slot, -1).to(tl.int64), mask=store_mask)
        else:
            tl.store(slot_mapping_ptr + token_idx, tl.zeros((TOKEN_BLOCK_SIZE,), dtype=tl.int64) - 1, mask=store_mask)
    elif compress_ratio != 1:
        compressed_position = tl.maximum(logical_position, 0) // compress_ratio
        logical_block = compressed_position // storage_block_size
        valid = (
            mapped
            & (logical_position >= 0)
            & ((logical_position + 1) % compress_ratio == 0)
            & (logical_block < num_block_table_columns)
        )
        physical_block = tl.load(
            block_table_ptr
            + request_idx.to(tl.int64) * block_table_stride_0
            + logical_block.to(tl.int64) * block_table_stride_1,
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid = valid & (physical_block >= 0) & (tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1) >= 0)
        slot = physical_block * storage_block_size + (compressed_position.to(tl.int64) % storage_block_size)
        tl.store(slot_mapping_ptr + token_idx, tl.where(valid, slot, -1).to(tl.int64), mask=store_mask)


@triton.jit(do_not_specialize=["num_reqs"])
def _qsa_work_ends_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    work_ends_ptr,
    num_reqs,
    compress_ratio: tl.constexpr,
    REQUEST_SCAN_SIZE: tl.constexpr,
):
    reqs = tl.arange(0, REQUEST_SCAN_SIZE)
    valid_req = reqs < num_reqs
    q_start = tl.load(query_start_loc_ptr + reqs, mask=valid_req, other=0)
    q_end = tl.load(query_start_loc_ptr + reqs + 1, mask=valid_req, other=0)
    seq_len = tl.load(seq_lens_ptr + reqs, mask=valid_req, other=0)
    q_len = q_end - q_start
    chunk_start = seq_len - q_len
    num_groups = seq_len // compress_ratio - chunk_start // compress_ratio
    work_counts = tl.where(q_len > 0, tl.maximum(num_groups, 1), 0)
    work_ends = tl.cumsum(tl.where(valid_req, work_counts, 0), axis=0)
    tl.store(work_ends_ptr + reqs, work_ends, mask=valid_req)


@triton.jit(do_not_specialize=["num_reqs", "max_num_work", "work_search_steps"])
def _qsa_work_meta_kernel(
    work_ends_ptr,
    k_work_metadata_ptr,
    num_reqs,
    max_num_work,
    work_search_steps,
    WORK_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    work = pid * WORK_BLOCK_SIZE + tl.arange(0, WORK_BLOCK_SIZE)
    in_bounds = work < max_num_work
    total_work = tl.load(work_ends_ptr + num_reqs - 1)
    active = in_bounds & (work < total_work)
    req = tl.zeros((WORK_BLOCK_SIZE,), dtype=tl.int32)
    for step_idx in tl.range(0, work_search_steps):
        step = 1 << (work_search_steps - step_idx - 1)
        cand = req + step
        valid_cand = cand < num_reqs
        cand_start = tl.load(work_ends_ptr + cand - 1, mask=valid_cand & active, other=total_work + 1)
        req = tl.where(active & valid_cand & (cand_start <= work), cand, req)
    owner_start = tl.load(work_ends_ptr + tl.maximum(req - 1, 0), mask=active & (req > 0), other=0)
    owner_start = tl.where(req == 0, 0, owner_start)
    tl.store(k_work_metadata_ptr + work * 2, tl.where(active, req, -1), mask=in_bounds)
    tl.store(k_work_metadata_ptr + work * 2 + 1, tl.where(active, work - owner_start, -1), mask=in_bounds)


def build_qsa_metadata_npu_triton(
    common_attn_metadata,
    token_to_req_buffer,
    logical_positions_buffer,
    visible_blocks_buffer,
    slot_mapping_buffer,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer=None,
    request_capacity: int | None = None,
):
    global _LOGGED_HIT
    num_tokens = common_attn_metadata.num_actual_tokens
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]
    slot_mapping = (
        slot_mapping_buffer[:num_tokens]
        if (circular_buffer_size > 0 or compress_ratio != 1)
        else common_attn_metadata.slot_mapping[:num_tokens]
    )
    has_work = k_work_metadata_buffer is not None and k_work_metadata_buffer.shape[0] > 0
    if num_tokens == 0 and not has_work:
        return token_to_req, logical_positions, visible_blocks, slot_mapping
    query_start_loc = common_attn_metadata.query_start_loc
    seq_lens = common_attn_metadata.seq_lens
    block_table = common_attn_metadata.block_table_tensor
    num_reqs = query_start_loc.shape[0] - 1
    if num_reqs <= 0:
        return qsa_indexer._build_qsa_metadata_torch(
            common_attn_metadata,
            token_to_req_buffer,
            logical_positions_buffer,
            visible_blocks_buffer,
            slot_mapping_buffer,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    if not _LOGGED_HIT:
        _LOGGED_HIT = True
        logger.info("[QSA-META-TRITON] Active num_reqs=%d num_tokens=%d", num_reqs, num_tokens)
    num_search_steps = max(0, int(math.ceil(math.log2(max(num_reqs, 1)))))
    if num_tokens > 0:
        token_block = 128
        _qsa_token_meta_kernel[(max(1, (num_tokens + token_block - 1) // token_block),)](
            query_start_loc,
            seq_lens,
            common_attn_metadata.slot_mapping,
            block_table,
            token_to_req,
            logical_positions,
            visible_blocks,
            slot_mapping,
            block_table.stride(0),
            block_table.stride(1),
            num_reqs,
            num_tokens,
            block_table.shape[1],
            num_search_steps=num_search_steps,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            has_block_table_cols=block_table.shape[1] > 0,
            TOKEN_BLOCK_SIZE=token_block,
        )
    if has_work:
        cap = max(int(request_capacity) if request_capacity is not None else num_reqs, num_reqs)
        req_scan_size = max(1, 1 << int(math.ceil(math.log2(max(cap, 1)))))
        key = (query_start_loc.device, req_scan_size)
        work_ends = _WORK_ENDS_CACHE.get(key)
        if work_ends is None:
            work_ends = torch.empty(req_scan_size, dtype=torch.int32, device=query_start_loc.device)
            _WORK_ENDS_CACHE[key] = work_ends
        _qsa_work_ends_kernel[(1,)](
            query_start_loc,
            seq_lens,
            work_ends,
            num_reqs,
            compress_ratio=compress_ratio,
            REQUEST_SCAN_SIZE=req_scan_size,
        )
        max_num_work = k_work_metadata_buffer.shape[0]
        work_block = 256
        _qsa_work_meta_kernel[(max(1, (max_num_work + work_block - 1) // work_block),)](
            work_ends,
            k_work_metadata_buffer,
            num_reqs,
            max_num_work,
            work_search_steps=num_search_steps,
            WORK_BLOCK_SIZE=work_block,
        )
    query_start_loc_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
    if (
        query_start_loc_cpu is not None
        and query_start_loc_cpu.numel() > 0
        and query_start_loc_cpu.numel() < getattr(common_attn_metadata, "num_reqs", num_reqs) + 1
    ):
        # Match upstream full-graph dummy request padding when FIA appends device boundaries.
        live = int(query_start_loc_cpu[-1])
        if 0 <= live < token_to_req.shape[0]:
            token_to_req[live:].zero_()
            logical_positions[live:].fill_(-1)
    return token_to_req, logical_positions, visible_blocks, slot_mapping
