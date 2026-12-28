# SPDX-License-Identifier: Apache-2.0
"""Min-Max Dynamic Programming pipeline stage layer partitioner."""

from __future__ import annotations

import math


def partition_layers_dp(
    num_layers: int,
    pp_degree: int,
    embed_weight_factor: float = 1.0,
    lm_head_weight_factor: float = 1.25,
) -> list[tuple[int, int]]:
    """Partition `num_layers` transformer blocks across `pp_degree` stages using Min-Max DP.

    Accounts for the embedding table memory/compute overhead on Stage 0 (`embed_weight_factor`)
    and the unquantized `lm_head` projection on Stage `pp_degree - 1` (`lm_head_weight_factor`),
    preventing final-stage HBM OOMs (e.g., Stage 4 of a PP=5 pipeline).

    Returns half-open contiguous intervals `[(layer_start, layer_end), ...]` of length `pp_degree`.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if pp_degree < 1:
        raise ValueError(f"pp_degree must be >= 1, got {pp_degree}")
    if pp_degree > num_layers:
        raise ValueError(f"pp_degree ({pp_degree}) cannot exceed num_layers ({num_layers})")
    if embed_weight_factor < 0.0:
        raise ValueError(f"embed_weight_factor must be >= 0.0, got {embed_weight_factor}")
    if lm_head_weight_factor < 0.0:
        raise ValueError(f"lm_head_weight_factor must be >= 0.0, got {lm_head_weight_factor}")

    if pp_degree == 1:
        return [(0, num_layers)]

    # Cost tuple minimized lexicographically:
    # (max_stage_load, sum_squared_stage_loads, last_stage_load)
    inf_cost: tuple[float, float, float] = (math.inf, math.inf, math.inf)
    dp: list[list[tuple[float, float, float]]] = [
        [inf_cost for _ in range(num_layers + 1)] for _ in range(pp_degree + 1)
    ]
    parent: list[list[int]] = [[-1 for _ in range(num_layers + 1)] for _ in range(pp_degree + 1)]

    # Base case: Stage 0 gets `n` layers (1 <= n <= num_layers - (pp_degree - 1))
    max_first = num_layers - (pp_degree - 1)
    for n in range(1, max_first + 1):
        load0 = float(n) + embed_weight_factor
        dp[1][n] = (load0, load0 * load0, 0.0)
        parent[1][n] = 0

    for k in range(2, pp_degree + 1):
        is_last = k == pp_degree
        extra = lm_head_weight_factor if is_last else 0.0
        min_n = k
        max_n = num_layers - (pp_degree - k)
        for n in range(min_n, max_n + 1):
            best_cost = inf_cost
            best_prev = -1
            for prev_n in range(k - 1, n):
                prev_max, prev_sq, _ = dp[k - 1][prev_n]
                if math.isinf(prev_max):
                    continue
                stage_layers = n - prev_n
                stage_load = float(stage_layers) + extra
                cand_max = max(prev_max, stage_load)
                cand_sq = prev_sq + stage_load * stage_load
                cand_last = stage_load if is_last else 0.0
                cand_cost = (cand_max, cand_sq, cand_last)
                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_prev = prev_n
            dp[k][n] = best_cost
            parent[k][n] = best_prev

    spans: list[tuple[int, int]] = []
    cur_end = num_layers
    for k in range(pp_degree, 0, -1):
        prev_end = parent[k][cur_end]
        if prev_end < 0:
            raise RuntimeError(
                f"DP reconstruction failed for num_layers={num_layers}, pp_degree={pp_degree}"
            )
        spans.append((prev_end, cur_end))
        cur_end = prev_end

    spans.reverse()
    return spans


def stage_layer_counts(spans: list[tuple[int, int]]) -> list[int]:
    """Return the per-stage layer count for a list of (layer_start, layer_end) intervals."""
    return [end - start for start, end in spans]
