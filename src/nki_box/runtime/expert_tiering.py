# SPDX-License-Identifier: Apache-2.0
"""v0.3 HBM3e <-> DDR5 MoE Expert Tiering via EWMA Router Frequency Histogram & Hysteresis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class ExpertTier(StrEnum):
    HBM3E_HOT = "hbm3e_hot"
    DDR5_COLD = "ddr5_cold"


@dataclass(frozen=True, slots=True)
class TierTransitionPlan:
    """Planned hot/cold expert swap between HBM3e and Host DDR5 for a single MoE layer."""

    layer_id: int
    evict_to_ddr5: tuple[int, ...]
    prefetch_to_hbm: tuple[int, ...]
    hot_experts_after: tuple[int, ...]
    estimated_pcie_transfer_bytes: int
    layer_hbm_hit_rate: float | None


@dataclass(frozen=True, slots=True)
class LayerTierSnapshot:
    """Current tier placement & EWMA routing frequencies for a single MoE layer."""

    layer_id: int
    hot_experts: tuple[int, ...]
    cold_experts: tuple[int, ...]
    ewma_frequencies: tuple[float, ...]
    hbm_hits: int
    ddr5_misses: int

    @property
    def hbm_hit_rate(self) -> float | None:
        total = self.hbm_hits + self.ddr5_misses
        return (self.hbm_hits / total) if total > 0 else None


class ExpertTieringManager:
    """EWMA router-frequency tracker and hot/cold HBM3e <-> DDR5 expert tiering planner."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_experts: int,
        hbm_slots_per_layer: int,
        expert_size_bytes: int,
        ewma_alpha: float = 0.2,
        promote_margin: float = 1.15,
        max_swaps_per_step: int = 4,
    ) -> None:
        if num_layers < 1 or num_experts < 1:
            raise ValueError("num_layers and num_experts must be >= 1.")
        if not 1 <= hbm_slots_per_layer <= num_experts:
            raise ValueError(
                f"hbm_slots_per_layer ({hbm_slots_per_layer}) must be in [1, {num_experts}]."
            )
        if not 0.0 < ewma_alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")
        if promote_margin < 1.0:
            raise ValueError(f"promote_margin hysteresis must be >= 1.0, got {promote_margin}")

        self.num_layers = num_layers
        self.num_experts = num_experts
        self.hbm_slots_per_layer = hbm_slots_per_layer
        self.expert_size_bytes = expert_size_bytes
        self.ewma_alpha = ewma_alpha
        self.promote_margin = promote_margin
        self.max_swaps_per_step = max_swaps_per_step

        self._ewma = np.zeros((num_layers, num_experts), dtype=np.float64)
        self._hot_sets: list[set[int]] = [
            set(range(hbm_slots_per_layer)) for _ in range(num_layers)
        ]
        self._hbm_hits = [0] * num_layers
        self._ddr5_misses = [0] * num_layers

    def _validate_layer(self, layer_id: int) -> None:
        if not 0 <= layer_id < self.num_layers:
            raise IndexError(f"layer_id {layer_id} out of range [0, {self.num_layers})")

    def record_routing(self, layer_id: int, routed_expert_ids: Sequence[int]) -> None:
        """Update EWMA frequency histogram and HBM/DDR5 hit-miss counters for one routing step."""
        self._validate_layer(layer_id)
        counts = np.zeros(self.num_experts, dtype=np.float64)
        hot = self._hot_sets[layer_id]
        for eid in routed_expert_ids:
            if not 0 <= eid < self.num_experts:
                raise IndexError(f"expert_id {eid} out of range [0, {self.num_experts})")
            counts[eid] += 1.0
            if eid in hot:
                self._hbm_hits[layer_id] += 1
            else:
                self._ddr5_misses[layer_id] += 1

        total = float(len(routed_expert_ids))
        obs = (counts / total) if total > 0.0 else counts
        self._ewma[layer_id] = (1.0 - self.ewma_alpha) * self._ewma[layer_id] + self.ewma_alpha * obs

    def plan_tier_transitions(self, layer_id: int) -> TierTransitionPlan:
        """Compute hysteresis-guarded hot/cold expert swaps without mutating current tiers."""
        self._validate_layer(layer_id)
        freqs = self._ewma[layer_id]
        hot = self._hot_sets[layer_id]
        cold = [e for e in range(self.num_experts) if e not in hot]

        # Sort current hot experts ascending by EWMA frequency (eviction candidates)
        hot_sorted = sorted(hot, key=lambda e: (freqs[e], e))
        # Sort current cold experts descending by EWMA frequency (prefetch candidates)
        cold_sorted = sorted(cold, key=lambda e: (-freqs[e], e))

        evict: list[int] = []
        prefetch: list[int] = []
        swap_limit = min(self.max_swaps_per_step, len(hot_sorted), len(cold_sorted))

        for idx in range(swap_limit):
            victim = hot_sorted[idx]
            candidate = cold_sorted[idx]
            cand_f = float(freqs[candidate])
            vict_f = float(freqs[victim])
            # Hysteresis rule: promote cold expert only when strictly hotter by promote_margin
            if cand_f > 0.0 and cand_f >= max(vict_f * self.promote_margin, vict_f + 1e-6):
                evict.append(victim)
                prefetch.append(candidate)
            else:
                break

        next_hot = (hot - set(evict)) | set(prefetch)
        # Only cold-to-HBM prefetch moves weights over PCIe (eviction drops clean read-only weights)
        transfer_bytes = len(prefetch) * self.expert_size_bytes
        total_lookups = self._hbm_hits[layer_id] + self._ddr5_misses[layer_id]
        hit_rate = (self._hbm_hits[layer_id] / total_lookups) if total_lookups > 0 else None

        return TierTransitionPlan(
            layer_id=layer_id,
            evict_to_ddr5=tuple(evict),
            prefetch_to_hbm=tuple(prefetch),
            hot_experts_after=tuple(sorted(next_hot)),
            estimated_pcie_transfer_bytes=transfer_bytes,
            layer_hbm_hit_rate=hit_rate,
        )

    def apply_plan(self, plan: TierTransitionPlan) -> None:
        """Commit a previously computed `TierTransitionPlan` to the layer residency table."""
        self._validate_layer(plan.layer_id)
        hot = self._hot_sets[plan.layer_id]
        hot.difference_update(plan.evict_to_ddr5)
        hot.update(plan.prefetch_to_hbm)
        if len(hot) != self.hbm_slots_per_layer:
            raise RuntimeError(
                f"Invariant violated on layer {plan.layer_id}: "
                f"hot count {len(hot)} != slots {self.hbm_slots_per_layer}"
            )

    def get_layer_snapshot(self, layer_id: int) -> LayerTierSnapshot:
        """Inspect current tier assignment and EWMA router frequencies for `layer_id`."""
        self._validate_layer(layer_id)
        hot = tuple(sorted(self._hot_sets[layer_id]))
        cold = tuple(e for e in range(self.num_experts) if e not in self._hot_sets[layer_id])
        return LayerTierSnapshot(
            layer_id=layer_id,
            hot_experts=hot,
            cold_experts=cold,
            ewma_frequencies=tuple(float(v) for v in self._ewma[layer_id]),
            hbm_hits=self._hbm_hits[layer_id],
            ddr5_misses=self._ddr5_misses[layer_id],
        )
