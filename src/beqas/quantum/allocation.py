from __future__ import annotations

import math

from .hamiltonian import MeasurementGroup
from .statistics import GroupStats


def allocate_shots(
    groups: tuple[MeasurementGroup, ...],
    total_shots: int,
    *,
    stats: dict[str, GroupStats] | None = None,
    variance_aware: bool = False,
    minimum: int = 1,
    variance_floor: float = 1e-6,
) -> dict[str, int]:
    """Allocate a total number of shots with exact integer accounting."""
    if not groups:
        return {}
    if minimum < 0 or total_shots < minimum * len(groups):
        raise ValueError("total_shots cannot satisfy the per-group minimum")
    remaining = total_shots - minimum * len(groups)
    if variance_aware:
        stats = stats or {}
        weights = [
            math.sqrt(max(variance_floor, stats.get(group.group_id, GroupStats(group.group_id)).sample_variance))
            for group in groups
        ]
    else:
        weights = [1.0] * len(groups)
    weight_sum = sum(weights)
    raw = [remaining * weight / weight_sum for weight in weights]
    base = [math.floor(value) for value in raw]
    leftovers = remaining - sum(base)
    order = sorted(range(len(groups)), key=lambda i: (raw[i] - base[i], -i), reverse=True)
    for index in order[:leftovers]:
        base[index] += 1
    return {group.group_id: minimum + base[index] for index, group in enumerate(groups)}

