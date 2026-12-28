# SPDX-License-Identifier: Apache-2.0
"""4x4 2D Torus coordinates, wrap-around directions, LNC addressing, and core range formatting."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from typing import Literal

from nki_box.contracts.hardware import ChipCoord

TorusDirection = Literal[
    "north",
    "south",
    "east",
    "west",
    "wrap_west",
    "wrap_east",
    "wrap_north",
    "wrap_south",
]


def coord_from_chip_id(chip_id: int, cols: int = 4, rows: int = 4) -> ChipCoord:
    """Convert a linear chip identifier (chip_id = cols * row + col) to ChipCoord."""
    max_chips = rows * cols
    if chip_id < 0 or chip_id >= max_chips:
        raise ValueError(f"chip_id {chip_id} out of bounds for {rows}x{cols} torus [0, {max_chips})")
    return ChipCoord(row=chip_id // cols, col=chip_id % cols)


def chip_id_from_coord(coord: ChipCoord, cols: int = 4) -> int:
    """Convert a ChipCoord into a linear chip identifier."""
    return coord.row * cols + coord.col


def torus_distance(a: ChipCoord, b: ChipCoord, rows: int = 4, cols: int = 4) -> int:
    """Compute Manhattan L1 distance between two chips on a (rows x cols) 2D torus."""
    if rows < 1 or cols < 1:
        raise ValueError(f"Torus dimensions must be positive, got {rows}x{cols}")
    if not (0 <= a.row < rows and 0 <= a.col < cols):
        raise ValueError(f"Coordinate {a} out of bounds for {rows}x{cols} torus")
    if not (0 <= b.row < rows and 0 <= b.col < cols):
        raise ValueError(f"Coordinate {b} out of bounds for {rows}x{cols} torus")

    dr = min((a.row - b.row) % rows, (b.row - a.row) % rows)
    dc = min((a.col - b.col) % cols, (b.col - a.col) % cols)
    return dr + dc


def direction_between(a: ChipCoord, b: ChipCoord, rows: int = 4, cols: int = 4) -> TorusDirection:
    """Return the 1-hop cardinal or torus wrap-around direction from chip `a` to chip `b`."""
    dist = torus_distance(a, b, rows=rows, cols=cols)
    if dist != 1:
        raise ValueError(
            f"direction_between requires torus_distance == 1, got {dist} between {a} and {b}"
        )

    if a.row == b.row:
        if b.col == a.col + 1:
            return "east"
        if b.col == a.col - 1:
            return "west"
        if a.col == 0 and b.col == cols - 1:
            return "wrap_west"
        if a.col == cols - 1 and b.col == 0:
            return "wrap_east"

    if a.col == b.col:
        if b.row == a.row + 1:
            return "south"
        if b.row == a.row - 1:
            return "north"
        if a.row == 0 and b.row == rows - 1:
            return "wrap_north"
        if a.row == rows - 1 and b.row == 0:
            return "wrap_south"

    raise ValueError(f"Unable to resolve 1-hop torus direction between {a} and {b}")


def lnc_id_for(chip_id: int, local_lnc: int, lncs_per_chip: int = 4) -> int:
    """Compute global Logical NeuronCore ID: lnc_id = chip_id * lncs_per_chip + local_lnc."""
    if chip_id < 0:
        raise ValueError(f"chip_id must be non-negative, got {chip_id}")
    if lncs_per_chip < 1:
        raise ValueError(f"lncs_per_chip must be >= 1, got {lncs_per_chip}")
    if not (0 <= local_lnc < lncs_per_chip):
        raise ValueError(f"local_lnc {local_lnc} out of range [0, {lncs_per_chip})")
    return chip_id * lncs_per_chip + local_lnc


def chip_and_local_from_lnc(lnc_id: int, lncs_per_chip: int = 4) -> tuple[int, int]:
    """Decode a global LNC ID into (chip_id, local_lnc)."""
    if lnc_id < 0:
        raise ValueError(f"lnc_id must be non-negative, got {lnc_id}")
    if lncs_per_chip < 1:
        raise ValueError(f"lncs_per_chip must be >= 1, got {lncs_per_chip}")
    return (lnc_id // lncs_per_chip, lnc_id % lncs_per_chip)


def chips_to_lnc_ids(chips: Sequence[ChipCoord], lncs_per_chip: int = 4) -> list[int]:
    """Expand an ordered sequence of ChipCoords into rank-ordered LNC IDs."""
    result: list[int] = []
    for coord in chips:
        result.extend(coord.lnc_ids(lncs_per_chip=lncs_per_chip))
    return result


def format_visible_cores(lnc_ids: Iterable[int]) -> str:
    """Format LNC IDs into compact sorted NEURON_RT_VISIBLE_CORES ranges (e.g. '0-15')."""
    unique_sorted = sorted(set(lnc_ids))
    if not unique_sorted:
        return ""
    if unique_sorted[0] < 0:
        raise ValueError(f"LNC IDs must be non-negative, got {unique_sorted[0]}")

    ranges: list[str] = []
    run_start = unique_sorted[0]
    run_end = unique_sorted[0]

    for val in unique_sorted[1:]:
        if val == run_end + 1:
            run_end = val
        else:
            ranges.append(f"{run_start}-{run_end}" if run_start != run_end else f"{run_start}")
            run_start = val
            run_end = val

    ranges.append(f"{run_start}-{run_end}" if run_start != run_end else f"{run_start}")
    return ",".join(ranges)


def parse_visible_cores(spec: str) -> list[int]:
    """Parse a NEURON_RT_VISIBLE_CORES string (e.g. '0-15' or '16-23,32-39') into sorted LNC IDs."""
    cleaned = spec.strip()
    if not cleaned:
        return []
    ids: list[int] = []
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty range segment in visible cores spec: '{spec}'")
        if "-" in token:
            start_s, end_s = token.split("-", maxsplit=1)
            start, end = int(start_s), int(end_s)
            if start < 0 or end < start:
                raise ValueError(f"Invalid range '{token}' in visible cores spec: '{spec}'")
            ids.extend(range(start, end + 1))
        else:
            val = int(token)
            if val < 0:
                raise ValueError(f"Negative core ID '{token}' in visible cores spec: '{spec}'")
            ids.append(val)
    return sorted(set(ids))


def is_chip_set_connected(
    chips: Sequence[ChipCoord],
    rows: int = 4,
    cols: int = 4,
    *,
    allowed_lnc_strides: set[int] | None = None,
    lncs_per_chip: int = 4,
) -> bool:
    """Return True iff `chips` is non-empty and forms a connected subgraph on the 2D torus.

    When `allowed_lnc_strides` is provided, only edges whose chip-to-chip LNC stride
    `abs(a.chip_id - b.chip_id) * lncs_per_chip` is in `allowed_lnc_strides` are traversed.
    """
    if not chips:
        return False
    unique_chips = list({c.chip_id: c for c in chips}.values())
    if len(unique_chips) == 1:
        c0 = unique_chips[0]
        return 0 <= c0.row < rows and 0 <= c0.col < cols

    for c in unique_chips:
        if not (0 <= c.row < rows and 0 <= c.col < cols):
            return False

    visited: set[int] = {unique_chips[0].chip_id}
    queue: deque[ChipCoord] = deque([unique_chips[0]])

    while queue:
        cur = queue.popleft()
        for nxt in unique_chips:
            if nxt.chip_id in visited:
                continue
            if torus_distance(cur, nxt, rows=rows, cols=cols) != 1:
                continue
            if allowed_lnc_strides is not None:
                stride = abs(cur.chip_id - nxt.chip_id) * lncs_per_chip
                if stride not in allowed_lnc_strides:
                    continue
            visited.add(nxt.chip_id)
            queue.append(nxt)

    return len(visited) == len(unique_chips)
