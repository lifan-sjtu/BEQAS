from __future__ import annotations

from dataclasses import dataclass, field
import math

from .hamiltonian import MeasurementGroup


def weighted_value(bitstring: str, group: MeasurementGroup) -> float:
    value = 0.0
    for term in group.terms:
        parity = sum(bit == "1" for bit, pauli in zip(bitstring, term.pauli) if pauli != "I")
        value += term.coefficient * (-1.0 if parity % 2 else 1.0)
    return value


@dataclass(slots=True)
class GroupStats:
    group_id: str
    shots: int = 0
    sum_y: float = 0.0
    sum_y2: float = 0.0

    def update(self, counts: dict[str, int], group: MeasurementGroup) -> None:
        added = 0
        for bitstring, count in counts.items():
            if count < 0:
                raise ValueError("counts cannot be negative")
            y = weighted_value(bitstring, group)
            self.sum_y += count * y
            self.sum_y2 += count * y * y
            added += count
        self.shots += added

    @property
    def mean(self) -> float:
        if self.shots == 0:
            raise ValueError("mean is undefined without samples")
        return self.sum_y / self.shots

    @property
    def sample_variance(self) -> float:
        if self.shots < 2:
            return 0.0
        centered = self.sum_y2 - self.sum_y * self.sum_y / self.shots
        return max(0.0, centered / (self.shots - 1))

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "shots": self.shots,
            "sum_y": self.sum_y,
            "sum_y2": self.sum_y2,
            "mean": self.mean if self.shots else None,
            "sample_variance": self.sample_variance,
        }


@dataclass(slots=True)
class EnergyEstimate:
    stream_id: str
    parameter_hash: str
    estimate_index: int
    identity_offset: float
    groups: tuple[MeasurementGroup, ...]
    stats: dict[str, GroupStats] = field(default_factory=dict)
    delta: float = 0.05

    @property
    def shots(self) -> int:
        return sum(stat.shots for stat in self.stats.values())

    @property
    def energy(self) -> float:
        if any(group.group_id not in self.stats or self.stats[group.group_id].shots == 0 for group in self.groups):
            raise ValueError("every measurement group must have samples")
        return self.identity_offset + sum(self.stats[group.group_id].mean for group in self.groups)

    @property
    def variance(self) -> float:
        return sum(
            self.stats[group.group_id].sample_variance / self.stats[group.group_id].shots
            for group in self.groups
            if self.stats[group.group_id].shots
        )

    @property
    def standard_error(self) -> float:
        return math.sqrt(max(0.0, self.variance))

    @property
    def hoeffding_radius(self) -> float:
        group_count = max(1, len(self.groups))
        delta_j = 6.0 * self.delta / (math.pi**2 * self.estimate_index**2)
        radius = 0.0
        for group in self.groups:
            samples = self.stats.get(group.group_id, GroupStats(group.group_id)).shots
            if samples == 0:
                return math.inf
            delta_jgs = delta_j / group_count * 6.0 / (math.pi**2 * samples**2)
            radius += group.bound * math.sqrt(2.0 * math.log(2.0 / delta_jgs) / samples)
        return radius

    @property
    def lower(self) -> float:
        return self.energy - self.hoeffding_radius

    @property
    def upper(self) -> float:
        return self.energy + self.hoeffding_radius

    def to_dict(self) -> dict[str, object]:
        return {
            "stream_id": self.stream_id,
            "parameter_hash": self.parameter_hash,
            "estimate_index": self.estimate_index,
            "energy": self.energy,
            "variance": self.variance,
            "standard_error": self.standard_error,
            "hoeffding_radius": self.hoeffding_radius,
            "lower": self.lower,
            "upper": self.upper,
            "shots": self.shots,
            "groups": {group_id: stats.to_dict() for group_id, stats in self.stats.items()},
        }

