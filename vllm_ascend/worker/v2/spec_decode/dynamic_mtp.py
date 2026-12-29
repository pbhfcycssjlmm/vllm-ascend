# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in batch-adaptive and multimodal-aware dynamic MTP controller for MRV2.

Design invariants:
- Strictly opt-in (default OFF via ``VLLM_ASCEND_DYNAMIC_MTP=1``).
- Hardware-agnostic (zero device-name branches; uses only batch/graph/metric state).
- Zero ACLGraph re-capture tax: every reachable uniform decode query width
  ``q in {1, ..., K_max + 1}`` is registered in ``decode_query_lens`` at startup,
  and per-request heterogeneous skipping is mechanically disabled under FULL
  ACLGraphs unless ``varlen_decode`` is active.
- Mathematically lossless: only adjusts the number of proposed draft tokens
  ``0 <= k <= K_max``; target verification and sampling remain exact.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _parse_bool(raw: object, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    return str(raw).strip().lower() in _TRUE_VALUES


def _normalize_schedule(
    raw_schedule: object,
) -> tuple[tuple[int, int, int], ...]:
    if not raw_schedule:
        return ()
    if not isinstance(raw_schedule, (list, tuple)):
        raise ValueError("Dynamic MTP schedule must be a sequence of (start, end, k) tuples.")
    parsed: list[tuple[int, int, int]] = []
    for entry in raw_schedule:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError(f"Invalid schedule entry {entry!r}; expected (start, end, k).")
        start, end, k = int(entry[0]), int(entry[1]), int(entry[2])
        if start <= 0 or end < start or k < 0:
            raise ValueError(f"Invalid schedule bounds {(start, end, k)!r}.")
        parsed.append((start, end, k))
    parsed.sort(key=lambda item: item[0])
    prev_end = 0
    for start, end, _ in parsed:
        if start <= prev_end:
            raise ValueError(f"Overlapping dynamic MTP schedule ranges near {start}.")
        prev_end = end
    if parsed[0][0] != 1:
        raise ValueError("First dynamic MTP schedule range must start at 1.")
    return tuple(parsed)


def _parse_config_mapping(raw: str) -> dict[str, object]:
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        loaded = json.loads(text)
        if not isinstance(loaded, dict):
            raise ValueError("VLLM_ASCEND_DYNAMIC_MTP_CONFIG JSON must be an object.")
        return loaded
    result: dict[str, object] = {}
    for pair in text.split(","):
        item = pair.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid key=value token in VLLM_ASCEND_DYNAMIC_MTP_CONFIG: {item!r}")
        key, val = item.split("=", 1)
        result[key.strip()] = val.strip()
    return result


@dataclass(frozen=True)
class DynamicMTPConfig:
    """Validated configuration for Ascend MRV2 dynamic MTP depth control."""

    enabled: bool = False
    schedule: tuple[tuple[int, int, int], ...] = ()
    hysteresis_reqs: int = 4
    min_hold_steps: int = 4
    max_scheduled_tokens_for_spec: int = 0
    disable_on_encoder_active: bool = True
    mm_ratio_threshold: float = 0.5
    mm_max_k: int = 0
    min_accept_rate: float = 0.35
    ema_decay: float = 0.85
    min_accept_samples: int = 16
    probe_interval_steps: int = 32
    per_req_skip_low_accept: bool = False
    req_min_accept_rate: float = 0.25
    req_min_accept_samples: int = 4
    skip_draft_prefill_on_zero: bool = False

    def __post_init__(self) -> None:
        if self.hysteresis_reqs < 0:
            raise ValueError("hysteresis_reqs must be >= 0.")
        if self.min_hold_steps < 0:
            raise ValueError("min_hold_steps must be >= 0.")
        if self.max_scheduled_tokens_for_spec < 0:
            raise ValueError("max_scheduled_tokens_for_spec must be >= 0.")
        if not (0.0 <= self.mm_ratio_threshold <= 1.0):
            raise ValueError("mm_ratio_threshold must be in [0.0, 1.0].")
        if self.mm_max_k < 0:
            raise ValueError("mm_max_k must be >= 0.")
        if not (0.0 <= self.min_accept_rate <= 1.0):
            raise ValueError("min_accept_rate must be in [0.0, 1.0].")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0.0, 1.0).")
        if self.min_accept_samples < 1:
            raise ValueError("min_accept_samples must be >= 1.")
        if self.probe_interval_steps < 1:
            raise ValueError("probe_interval_steps must be >= 1.")
        if not (0.0 <= self.req_min_accept_rate <= 1.0):
            raise ValueError("req_min_accept_rate must be in [0.0, 1.0].")
        if self.req_min_accept_samples < 1:
            raise ValueError("req_min_accept_samples must be >= 1.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DynamicMTPConfig:
        source = os.environ if env is None else env
        enabled = _parse_bool(source.get("VLLM_ASCEND_DYNAMIC_MTP"), default=False)
        if not enabled:
            return cls(enabled=False)
        raw_cfg = source.get("VLLM_ASCEND_DYNAMIC_MTP_CONFIG", "")
        parsed = _parse_config_mapping(raw_cfg)
        schedule = _normalize_schedule(parsed.get("schedule"))
        return cls(
            enabled=True,
            schedule=schedule,
            hysteresis_reqs=int(parsed.get("hysteresis_reqs", 4)),
            min_hold_steps=int(parsed.get("min_hold_steps", 4)),
            max_scheduled_tokens_for_spec=int(parsed.get("max_scheduled_tokens_for_spec", 0)),
            disable_on_encoder_active=_parse_bool(parsed.get("disable_on_encoder_active"), default=True),
            mm_ratio_threshold=float(parsed.get("mm_ratio_threshold", 0.5)),
            mm_max_k=int(parsed.get("mm_max_k", 0)),
            min_accept_rate=float(parsed.get("min_accept_rate", 0.35)),
            ema_decay=float(parsed.get("ema_decay", 0.85)),
            min_accept_samples=int(parsed.get("min_accept_samples", 16)),
            probe_interval_steps=int(parsed.get("probe_interval_steps", 32)),
            per_req_skip_low_accept=_parse_bool(parsed.get("per_req_skip_low_accept"), default=False),
            req_min_accept_rate=float(parsed.get("req_min_accept_rate", 0.25)),
            req_min_accept_samples=int(parsed.get("req_min_accept_samples", 4)),
            skip_draft_prefill_on_zero=_parse_bool(parsed.get("skip_draft_prefill_on_zero"), default=False),
        )


def build_default_schedule(max_num_seqs: int, max_k: int) -> tuple[tuple[int, int, int], ...]:
    """Build a conservative monotonic batch-size schedule when none is provided.

    Leaves low/medium concurrency at ``max_k`` and steps down cleanly toward 0
    near high-concurrency saturation.
    """
    if max_num_seqs <= 0 or max_k <= 0:
        return ()
    if max_k == 1:
        cut = max(1, (max_num_seqs * 3) // 4)
        if cut >= max_num_seqs:
            return ((1, max_num_seqs, 1),)
        return ((1, cut, 1), (cut + 1, max_num_seqs, 0))
    levels = list(range(max_k, -1, -1))
    num_levels = len(levels)
    schedule: list[tuple[int, int, int]] = []
    start = 1
    for idx, k in enumerate(levels):
        if start > max_num_seqs:
            break
        if idx == num_levels - 1:
            end = max_num_seqs
        else:
            frac = (idx + 1) / num_levels
            end = max(start, min(max_num_seqs, int(math.ceil(max_num_seqs * frac))))
        schedule.append((start, end, k))
        start = end + 1
    return tuple(schedule)


def expand_decode_query_lens(
    base_query_lens: Mapping[int, int],
    max_num_seqs: int,
    max_k: int,
    *,
    num_new_sampled_tokens: int = 1,
    schedule: tuple[tuple[int, int, int], ...] = (),
    capture_request_sizes: Sequence[int] | None = None,
) -> dict[int, int]:
    """Ensure every dynamically reachable decode query width has a pre-captured graph.

    Guarantees:
    - ``q = num_new_sampled_tokens`` (i.e. ``k = 0``) always covers ``max_num_seqs``
      so any overload, ViT, multimodal, or acceptance guard can drop to ``k = 0``
      at any batch size with zero ACLGraph re-capture or eager fallback.
    - Every ``k`` present in ``schedule`` (or ``0..max_k`` when ``schedule`` is
      empty) has its ``q = k + num_new_sampled_tokens`` covered up to the largest
      batch size where that ``k`` can be chosen, aligned upward to the next
      ``capture_request_sizes`` bucket (clamped to ``max_num_seqs``) so unaligned
      tier limits never silently fall back to eager/piecewise.
    """
    expanded: dict[int, int] = {int(q): min(int(n), max_num_seqs) for q, n in base_query_lens.items() if int(n) > 0}
    if max_num_seqs <= 0 or num_new_sampled_tokens <= 0:
        return expanded

    # k = 0 must be reachable at every batch size up to max_num_seqs.
    expanded[num_new_sampled_tokens] = max(expanded.get(num_new_sampled_tokens, 0), max_num_seqs)

    if schedule:
        # Carry forward last tier through max_num_seqs (matches vLLM build_dynamic_sd_schedule_lookup).
        tier_max_bsz: dict[int, int] = {}
        last_k = 0
        last_end = 0
        for _, end, raw_k in schedule:
            k = min(max(raw_k, 0), max_k)
            clamped_end = min(end, max_num_seqs)
            if clamped_end > 0:
                tier_max_bsz[k] = max(tier_max_bsz.get(k, 0), clamped_end)
            last_k = k
            last_end = max(last_end, end)
        if last_end < max_num_seqs:
            tier_max_bsz[last_k] = max(tier_max_bsz.get(last_k, 0), max_num_seqs)
        # Acceptance-probe and MM-cap can select intermediate k (e.g. k=1) at
        # any batch size covered by a higher tier; propagate upper-tier reach down.
        running_max_bsz = 0
        for k in range(max_k, 0, -1):
            running_max_bsz = max(running_max_bsz, tier_max_bsz.get(k, 0))
            if running_max_bsz > 0:
                q = k + num_new_sampled_tokens
                expanded[q] = max(expanded.get(q, 0), running_max_bsz)
    else:
        for k in range(1, max_k + 1):
            q = k + num_new_sampled_tokens
            expanded[q] = max(expanded.get(q, 0), max_num_seqs)

    if capture_request_sizes:
        sorted_sizes = sorted(int(s) for s in capture_request_sizes if int(s) > 0)
        if sorted_sizes:
            for q, req_limit in list(expanded.items()):
                if req_limit <= 0 or req_limit >= max_num_seqs:
                    continue
                for bucket in sorted_sizes:
                    if bucket >= req_limit:
                        expanded[q] = min(bucket, max_num_seqs)
                        break
    return dict(sorted(expanded.items()))


@dataclass(frozen=True)
class StepMTPDecision:
    """Result of one step's dynamic MTP depth selection."""

    num_spec_tokens: int
    reason: str
    batch_accept_ema: float | None = None


class DynamicMTPController:
    """Stateful per-step controller for MRV2 dynamic speculative depth.

    Tracks batch hysteresis, upgrade hold windows, multimodal/encoder load,
    and per-request / batch EWMA draft acceptance rates with O(B) pure-CPU cost.
    """

    def __init__(
        self,
        config: DynamicMTPConfig,
        *,
        max_num_seqs: int,
        max_spec_tokens: int,
        base_schedule: tuple[tuple[int, int, int], ...] = (),
    ) -> None:
        self.config = config
        self.max_num_seqs = max(1, int(max_num_seqs))
        self.max_spec_tokens = max(0, int(max_spec_tokens))
        effective_schedule = config.schedule or base_schedule
        if not effective_schedule and self.max_spec_tokens > 0:
            effective_schedule = build_default_schedule(self.max_num_seqs, self.max_spec_tokens)
        self.schedule = effective_schedule
        self._dense_schedule = self._build_dense_lookup(effective_schedule)
        self._max_bsz_for_k = self._compute_max_bsz_for_k()

        self._current_k: int = self.max_spec_tokens
        self._upgrade_streak: int = 0
        self._steps_since_probe: int = 0
        self._batch_accept_ema: float | None = None
        self._batch_accept_samples: int = 0
        self._req_accept_ema: dict[str, tuple[float, int]] = {}
        self.total_steps: int = 0
        self.downgrade_events: int = 0
        self.upgrade_events: int = 0

    def _build_dense_lookup(self, schedule: tuple[tuple[int, int, int], ...]) -> list[int]:
        dense = [self.max_spec_tokens] * (self.max_num_seqs + 1)
        dense[0] = 0
        if not schedule:
            return dense
        next_bsz = 1
        last_k = self.max_spec_tokens
        for start, end, raw_k in schedule:
            k = min(max(raw_k, 0), self.max_spec_tokens)
            for b in range(next_bsz, min(start, self.max_num_seqs + 1)):
                dense[b] = last_k
            for b in range(max(start, next_bsz), min(end, self.max_num_seqs) + 1):
                dense[b] = k
            next_bsz = max(next_bsz, end + 1)
            last_k = k
            if next_bsz > self.max_num_seqs:
                break
        for b in range(next_bsz, self.max_num_seqs + 1):
            dense[b] = last_k
        return dense

    def _compute_max_bsz_for_k(self) -> dict[int, int]:
        max_bsz: dict[int, int] = {0: self.max_num_seqs}
        for b in range(1, self.max_num_seqs + 1):
            k_b = self._dense_schedule[b]
            for k in range(1, k_b + 1):
                max_bsz[k] = b
        return max_bsz

    @property
    def current_k(self) -> int:
        return self._current_k

    @property
    def batch_accept_ema(self) -> float | None:
        return self._batch_accept_ema

    def get_decode_query_lens(
        self,
        base_query_lens: Mapping[int, int],
        *,
        num_new_sampled_tokens: int = 1,
    ) -> dict[int, int]:
        return expand_decode_query_lens(
            base_query_lens,
            self.max_num_seqs,
            self.max_spec_tokens,
            num_new_sampled_tokens=num_new_sampled_tokens,
            schedule=self.schedule,
        )

    def decide_step_k(
        self,
        *,
        num_reqs: int,
        total_scheduled_tokens: int,
        has_prefill: bool = False,
        num_encoder_inputs: int = 0,
        num_mm_reqs: int = 0,
    ) -> StepMTPDecision:
        """Select uniform ``k in [0, max_spec_tokens]`` for the next proposal."""
        self.total_steps += 1
        if self.max_spec_tokens == 0 or num_reqs <= 0:
            self._current_k = 0
            self._upgrade_streak = 0
            return StepMTPDecision(0, "empty_or_disabled", self._batch_accept_ema)

        clamped_reqs = min(num_reqs, self.max_num_seqs)
        tier_k = self._dense_schedule[clamped_reqs]
        desired_k = tier_k
        reason = "batch_tier"

        if self.config.disable_on_encoder_active and num_encoder_inputs > 0:
            desired_k = 0
            reason = "encoder_active"
        elif (
            self.config.max_scheduled_tokens_for_spec > 0
            and total_scheduled_tokens > self.config.max_scheduled_tokens_for_spec
        ):
            desired_k = 0
            reason = "token_surge"
        elif (
            self.config.mm_ratio_threshold > 0.0
            and (num_mm_reqs / float(num_reqs)) >= self.config.mm_ratio_threshold
            and self.config.mm_max_k < desired_k
        ):
            desired_k = min(desired_k, self.config.mm_max_k)
            reason = "mm_ratio"

        # Online EWMA acceptance guard with periodic single-step k=1 probe.
        if (
            desired_k > 0
            and self.config.min_accept_rate > 0.0
            and self._batch_accept_samples >= self.config.min_accept_samples
            and self._batch_accept_ema is not None
            and self._batch_accept_ema < self.config.min_accept_rate
        ):
            self._steps_since_probe += 1
            if self._steps_since_probe >= self.config.probe_interval_steps:
                self._steps_since_probe = 0
                probe_k = min(1, desired_k)
                self._current_k = probe_k
                self._upgrade_streak = 0
                return StepMTPDecision(probe_k, "accept_probe", self._batch_accept_ema)
            desired_k = 0
            reason = "low_accept"
        elif desired_k > 0:
            self._steps_since_probe = 0

        # Immediate downgrade for SLA protection; hysteresis + hold for upgrades.
        if desired_k < self._current_k:
            self._current_k = desired_k
            self._upgrade_streak = 0
            self.downgrade_events += 1
            return StepMTPDecision(desired_k, reason, self._batch_accept_ema)

        if desired_k > self._current_k:
            # Find highest candidate <= desired_k that clears hysteresis deadband.
            candidate_k = self._current_k
            for k in range(desired_k, self._current_k, -1):
                tier_cap = self._max_bsz_for_k.get(k, 0)
                if tier_cap <= 0:
                    continue
                limit = (
                    self.max_num_seqs
                    if tier_cap >= self.max_num_seqs
                    else max(1, tier_cap - self.config.hysteresis_reqs)
                )
                if clamped_reqs <= limit:
                    candidate_k = k
                    break
            if candidate_k > self._current_k:
                self._upgrade_streak += 1
                if self._upgrade_streak >= max(1, self.config.min_hold_steps):
                    self._current_k = candidate_k
                    self._upgrade_streak = 0
                    self.upgrade_events += 1
                    return StepMTPDecision(candidate_k, f"upgrade:{reason}", self._batch_accept_ema)
                return StepMTPDecision(self._current_k, "hold_upgrade", self._batch_accept_ema)
            self._upgrade_streak = 0
            return StepMTPDecision(self._current_k, "hysteresis_hold", self._batch_accept_ema)

        self._upgrade_streak = 0
        if has_prefill and desired_k == 0 and reason == "batch_tier":
            reason = "batch_tier_prefill"
        return StepMTPDecision(self._current_k, reason, self._batch_accept_ema)

    def observe_verification(
        self,
        per_req_drafted_accepted: Iterable[tuple[str, int, int]],
        finished_req_ids: Iterable[str] = (),
    ) -> None:
        """Update batch & per-request EWMA acceptance statistics."""
        decay = self.config.ema_decay
        total_drafted = 0
        total_accepted = 0
        for req_id, drafted, accepted in per_req_drafted_accepted:
            if drafted <= 0:
                continue
            clamped_acc = min(max(accepted, 0), drafted)
            rate = clamped_acc / float(drafted)
            prev = self._req_accept_ema.get(req_id)
            if prev is None:
                self._req_accept_ema[req_id] = (rate, drafted)
            else:
                prev_ema, prev_count = prev
                self._req_accept_ema[req_id] = (decay * prev_ema + (1.0 - decay) * rate, prev_count + drafted)
            total_drafted += drafted
            total_accepted += clamped_acc

        if total_drafted > 0:
            step_rate = total_accepted / float(total_drafted)
            if self._batch_accept_ema is None:
                self._batch_accept_ema = step_rate
            else:
                self._batch_accept_ema = decay * self._batch_accept_ema + (1.0 - decay) * step_rate
            self._batch_accept_samples += total_drafted

        for req_id in finished_req_ids:
            self._req_accept_ema.pop(req_id, None)

    def select_per_req_spec_mask(
        self,
        req_ids: Iterable[str],
        req_is_mm: Mapping[str, bool] | None = None,
        *,
        allow_heterogeneous: bool = False,
    ) -> dict[str, bool]:
        """Return per-request eligibility mask for speculative drafting.

        Mechanically returns all-True when ``allow_heterogeneous`` is False
        (e.g., under FULL ACLGraph mode) so uniform decode graphs are never broken.
        """
        ids = list(req_ids)
        if not allow_heterogeneous or not self.config.per_req_skip_low_accept:
            return {req_id: True for req_id in ids}
        mm_map = req_is_mm or {}
        mask: dict[str, bool] = {}
        for req_id in ids:
            if mm_map.get(req_id, False) and self.config.mm_max_k == 0:
                mask[req_id] = False
                continue
            stats = self._req_accept_ema.get(req_id)
            if (
                stats is not None
                and stats[1] >= self.config.req_min_accept_samples
                and stats[0] < self.config.req_min_accept_rate
            ):
                mask[req_id] = False
                continue
            mask[req_id] = True
        return mask
