"""The sampled-objective contract consumed by the unified search loop."""
from __future__ import annotations

from typing import Protocol

from beqas.quantum import GroupStats, MeasurementGroup


class Objective(Protocol):
    """A budgeted score defined only through finite-shot measurements.

    ``search`` never reads the task's ideal state, Hamiltonian matrix or target
    distribution.  It only composes the three operations below.
    """

    groups: tuple[MeasurementGroup, ...]

    def sample(self, circuit, group: MeasurementGroup, shots: int, rng) -> dict[str, int]:
        """Return one finite-shot measurement histogram for ``group``."""

    def summarize(self, counts: dict) -> tuple[float, dict[str, GroupStats]]:
        """Turn accumulated histograms into a score (larger is better)."""

    def radius(self, group: MeasurementGroup, shots: int, delta: float) -> float:
        """Return a high-probability error radius for the group contribution."""
