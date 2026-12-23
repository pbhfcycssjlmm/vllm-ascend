# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import get_kv_cache_tensor_layers


def _make_int8_block_views(
    tensor: torch.Tensor,
    num_blocks: int,
    physical_blocks_per_manager_block: int,
    bytes_per_physical_block: int,
) -> list[tuple[torch.Tensor, int]]:
    """Build zero-copy ``[num_blocks, page_bytes]`` cache views."""
    required_blocks = num_blocks * physical_blocks_per_manager_block
    if tensor.ndim < 1 or tensor.shape[0] < required_blocks:
        raise ValueError(
            "KV cache tensor has too few physical blocks: "
            f"shape={tuple(tensor.shape)}, num_blocks={num_blocks}, "
            "physical_blocks_per_manager_block="
            f"{physical_blocks_per_manager_block}"
        )

    element_size = tensor.element_size()
    physical_stride_bytes = tensor.stride(0) * element_size
    expected_stride = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != expected_stride:
            raise ValueError(
                "Cannot offload an Ascend KV cache whose block payload is "
                f"non-contiguous: shape={tuple(tensor.shape)}, "
                f"stride={tensor.stride()}"
            )
        expected_stride *= size
    if physical_stride_bytes < bytes_per_physical_block:
        raise ValueError(
            "Ascend KV cache blocks overlap in storage: "
            f"stride_bytes={physical_stride_bytes}, "
            f"physical_block_bytes={bytes_per_physical_block}"
        )
    byte_offset = tensor.storage_offset() * element_size
    raw = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(tensor.untyped_storage())
    factor = physical_blocks_per_manager_block
    if factor > 1 and physical_stride_bytes != bytes_per_physical_block:
        manager_stride_bytes = physical_stride_bytes * factor
        return [
            (
                torch.as_strided(
                    raw,
                    (num_blocks, bytes_per_physical_block),
                    (manager_stride_bytes, 1),
                    byte_offset + sub * physical_stride_bytes,
                ),
                bytes_per_physical_block,
            )
            for sub in range(factor)
        ]

    page_size_bytes = bytes_per_physical_block * factor
    manager_stride_bytes = physical_stride_bytes * factor
    return [
        (
            torch.as_strided(
                raw,
                (num_blocks, page_size_bytes),
                (manager_stride_bytes, 1),
                byte_offset,
            ),
            page_size_bytes,
        )
    ]


def _make_int8_single_tensor_view(
    layer_cache: torch.Tensor,
    num_blocks: int,
    page_size_bytes: int,
    unpadded_page_size_bytes: int,
    layer_is_packed: bool,
) -> tuple[torch.Tensor, int]:
    element_size = layer_cache.element_size()
    phys_block_bytes = math.prod(layer_cache.shape[1:]) * element_size
    factor = (
        unpadded_page_size_bytes // phys_block_bytes
        if phys_block_bytes > 0
        and unpadded_page_size_bytes % phys_block_bytes == 0
        and layer_cache.shape[0] >= num_blocks * (unpadded_page_size_bytes // phys_block_bytes)
        else 1
    )
    if factor > 1:
        phys_stride_bytes = layer_cache.stride(0) * element_size
        if phys_stride_bytes != phys_block_bytes:
            raise ValueError(
                "Cannot coalesce a non-contiguous single-tensor Ascend KV cache layout: "
                f"stride_bytes={phys_stride_bytes}, physical_block_bytes={phys_block_bytes}"
            )
        block_stride_bytes = phys_stride_bytes * factor
        view_page_bytes = unpadded_page_size_bytes
    else:
        view_page_bytes = page_size_bytes
        block_stride_bytes = layer_cache.stride(0) * element_size if layer_is_packed else view_page_bytes
    raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(layer_cache.untyped_storage())
    view = torch.as_strided(
        raw,
        (num_blocks, view_page_bytes),
        (block_stride_bytes, 1),
        layer_cache.storage_offset() * element_size,
    )
    return view, unpadded_page_size_bytes


def _canonicalize_split_cache(
    cache_parts: Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Canonicalize separate K/V, scale, or recurrent-state tensors."""
    parts = tuple(cache_parts)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")

    part_block_bytes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if any(size <= 0 for size in part_block_bytes):
        raise ValueError("Ascend KV cache components must be non-empty")

    # Coalesce adjacent equal-sized interleaved K/V pairs into 1 contiguous DMA view
    # (prior art: vllm-project/vllm-ascend#24366).
    if len(parts) == 2:
        first, second = parts
        first_bytes, second_bytes = part_block_bytes
        pair_bytes = first_bytes + second_bytes
        physical_stride_bytes = first.stride(0) * first.element_size()
        if (
            first_bytes == second_bytes
            and first.shape == second.shape
            and first.stride() == second.stride()
            and first.element_size() == second.element_size()
            and first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
            and first.data_ptr() + first_bytes == second.data_ptr()
            and physical_stride_bytes == pair_bytes
            and unpadded_page_size_bytes % pair_bytes == 0
        ):
            for part in parts:
                expected_stride = 1
                for size, stride in zip(reversed(part.shape[1:]), reversed(part.stride()[1:])):
                    if size > 1 and stride != expected_stride:
                        raise ValueError(
                            "Cannot offload an Ascend KV cache whose block payload is "
                            f"non-contiguous: shape={tuple(part.shape)}, stride={part.stride()}"
                        )
                    expected_stride *= size
            factor = unpadded_page_size_bytes // pair_bytes
            if first.shape[0] < num_blocks * factor:
                raise ValueError("QSA K/V pair view has too few physical pages")
            byte_offset = first.storage_offset() * first.element_size()
            manager_stride = physical_stride_bytes * factor
            if byte_offset + (num_blocks - 1) * manager_stride + unpadded_page_size_bytes > (
                first.untyped_storage().nbytes()
            ):
                raise ValueError("QSA K/V pair view exceeds its backing storage")
            raw = torch.empty(0, dtype=torch.int8, device=first.device).set_(first.untyped_storage())
            view = torch.as_strided(
                raw,
                (num_blocks, unpadded_page_size_bytes),
                (manager_stride, 1),
                byte_offset,
            )
            return ((view, unpadded_page_size_bytes),)

    # Some backends expose component views and an overlapping full-page view.
    # Use the full view only if it really contains every component's first
    # physical block; comparing shapes alone can silently omit V or scales.
    selected: tuple[tuple[torch.Tensor, int], ...] | None = None
    for part, part_bytes in sorted(zip(parts, part_block_bytes), key=lambda item: item[1], reverse=True):
        if unpadded_page_size_bytes % part_bytes:
            continue
        factor = unpadded_page_size_bytes // part_bytes
        candidate_start = part.data_ptr()
        candidate_end = candidate_start + part_bytes
        candidate_storage_ptr = part.untyped_storage().data_ptr()
        contains_all_parts = all(
            other.untyped_storage().data_ptr() == candidate_storage_ptr
            and candidate_start <= other.data_ptr()
            and other.data_ptr() + other_bytes <= candidate_end
            for other, other_bytes in zip(parts, part_block_bytes)
        )
        if contains_all_parts and part.shape[0] >= num_blocks * factor:
            selected = ((part, part_bytes),)
            break

    if selected is None:
        bytes_per_physical_block = sum(part_block_bytes)
        if unpadded_page_size_bytes % bytes_per_physical_block:
            raise ValueError(
                "Ascend KV cache components do not cover one logical page: "
                f"component_bytes={part_block_bytes}, "
                f"page_size_bytes={unpadded_page_size_bytes}"
            )
        selected = tuple(zip(parts, part_block_bytes))

    bytes_per_physical_block = sum(size for _, size in selected)
    factor = unpadded_page_size_bytes // bytes_per_physical_block
    views: list[tuple[torch.Tensor, int]] = []
    for part, part_bytes in selected:
        views.extend(_make_int8_block_views(part, num_blocks, factor, part_bytes))
    return tuple(views)


class AscendOffloadingConnectorWorker(OffloadingConnectorWorker):
    """Offloading worker boundary supporting Ascend's split KV layouts."""

    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        ],
    ) -> None:
        kv_cache_config = self.kv_cache_config
        # Only the groups the scheduler actually offloads, i.e. the same
        # selection as vLLM's native offloading worker. Hybrid models expose
        # extra non-prefix-cacheable groups (e.g. DeepSeek-V4.1 Engram and
        # sparse attention); registering those here would make the group count
        # diverge from GPULoadStoreSpec.group_sizes and misalign block ids.
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in get_offloading_group_ids(kv_cache_config)
        )

        requires_layout_adaptation = False
        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]
                if (
                    isinstance(layer_spec, AttentionSpec)
                    and (
                        not isinstance(layer_cache, torch.Tensor)
                        or (layer_cache.ndim >= 1 and layer_cache.shape[0] > kv_cache_config.num_blocks)
                    )
                ) or (isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, (tuple, list))):
                    requires_layout_adaptation = True
                    break
            if requires_layout_adaptation:
                break

        if not requires_layout_adaptation:
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return

        num_blocks = kv_cache_config.num_blocks
        mappings = derive_canonical_mappings(
            self.vllm_config,
            kv_cache_config,
            kv_caches,  # type: ignore[arg-type]
        )
        layer_is_packed = {
            layer_name: bool(kv_tensor.block_stride)
            for kv_tensor in kv_cache_config.kv_cache_tensors
            for layer_name in get_kv_cache_tensor_layers(kv_tensor)
        }

        canonical_tensors: list[CanonicalKVCacheTensor] = []
        tensor_indices: dict[tuple[int, int, int], int] = {}
        refs_by_layer: dict[str, list[CanonicalKVCacheRef]] = {}

        def add_view(
            layer_name: str,
            tensor: torch.Tensor,
            copy_size_bytes: int,
            mapping: CanonicalPageMapping | None = None,
        ) -> None:
            key = (tensor.data_ptr(), tensor.stride(0), tensor.shape[1])
            tensor_idx = tensor_indices.get(key)
            if tensor_idx is None:
                tensor_idx = len(canonical_tensors)
                tensor_indices[key] = tensor_idx
                canonical_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=tensor.shape[1],
                    )
                )
            if mapping is not None:
                assert mapping.local_page_size_bytes == copy_size_bytes
            refs_by_layer.setdefault(layer_name, []).append(
                CanonicalKVCacheRef(
                    tensor_idx=tensor_idx,
                    page_size_bytes=copy_size_bytes,
                    mapping=mapping,
                )
            )

        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                if layer_name in refs_by_layer:
                    continue
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]

                if isinstance(layer_spec, AttentionSpec):
                    if isinstance(layer_cache, torch.Tensor):
                        view, copy_size = _make_int8_single_tensor_view(
                            layer_cache,
                            num_blocks,
                            layer_spec.page_size_bytes,
                            layer_spec.unpadded_page_size_bytes,
                            layer_is_packed.get(layer_name, False),
                        )
                        add_view(
                            layer_name,
                            view,
                            copy_size,
                            mappings.get(layer_name),
                        )
                    elif isinstance(layer_cache, (tuple, list)):
                        if group.role is KVCacheGroupRole.HISPARSE_INDEXER and isinstance(
                            layer_spec, AscendSFAIndexerCacheSpec
                        ):
                            from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                            layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                            layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                        views = _canonicalize_split_cache(
                            layer_cache,
                            num_blocks,
                            layer_spec.unpadded_page_size_bytes,
                        )
                        # A page mapping describes the complete local page and
                        # is valid only when one canonical view covers it. For
                        # genuinely split K/V refs, leave mapping unset rather
                        # than applying incorrect offsets to every component.
                        mapping = None
                        for view, copy_size_bytes in views:
                            add_view(
                                layer_name,
                                view,
                                copy_size_bytes,
                                mapping,
                            )
                    else:
                        raise TypeError(f"Unsupported KV cache type for {layer_name}: {type(layer_cache).__name__}")
                elif isinstance(layer_spec, MambaSpec):
                    if not isinstance(layer_cache, (tuple, list)) or not layer_cache:
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a non-empty tuple or list")
                    unpadded_page_size_bytes = sum(
                        math.prod(state.shape[1:]) * state.element_size() for state in layer_cache
                    )
                    expected_page_size_bytes = replace(layer_spec, page_size_padded=None).page_size_bytes
                    if unpadded_page_size_bytes != expected_page_size_bytes:
                        raise ValueError(
                            f"Mamba KV cache page size mismatch for {layer_name}: "
                            f"tensors={unpadded_page_size_bytes}, "
                            f"spec={expected_page_size_bytes}"
                        )
                    for view, copy_size_bytes in _canonicalize_split_cache(
                        layer_cache,
                        num_blocks,
                        unpadded_page_size_bytes,
                    ):
                        add_view(layer_name, view, copy_size_bytes)
                else:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_spec).__name__}")

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in group.layer_names:
                group_refs.extend(refs_by_layer[layer_name])
            group_data_refs.append(group_refs)

        if not canonical_tensors:
            raise ValueError("No KV cache tensors were registered for native offloading")
        self._init_worker(
            CanonicalKVCaches(
                tensors=canonical_tensors,
                group_data_refs=group_data_refs,
            )
        )


class AscendOffloadingConnector(OffloadingConnector):
    """vLLM OffloadingConnector with an Ascend layout adapter."""

    connector_worker: OffloadingConnectorWorker | None

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # Upstream OffloadingConnector requests LBHNC (HND) for CUDA kernels,
        # which would force non-HiSparse Ascend GQA models onto 4D BNSD even
        # when legacy combined [K|V] pages are non-contiguous (unsupported by
        # arch22 FIA for shapes like head_dim=128). AscendOffloadingConnectorWorker
        # transfers raw block bytes and is layout-agnostic across NHD and HND,
        # so only require BLHNC for HiSparse and let default/env layout apply.
        if vllm_config.attention_config.hisparse_config is not None:
            return "BLHNC"
        return None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        connector_worker = self.connector_worker
        if connector_worker is not None:
            self.connector_worker = AscendOffloadingConnectorWorker(
                connector_worker.spec,
                vllm_config,
                kv_cache_config,
            )
