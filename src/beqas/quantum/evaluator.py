from __future__ import annotations

from dataclasses import dataclass
import itertools
import uuid
from typing import Callable

import numpy as np

from beqas.backends import SamplingBackend
from beqas.budget import BudgetLedger
from beqas.circuits import Candidate

from .hamiltonian import Hamiltonian, MeasurementGroup
from .statistics import EnergyEstimate, GroupStats


@dataclass(frozen=True, slots=True)
class Evaluation:
    parameter_hash: str
    group_id: str
    shots: int
    sum_y: float
    sum_y2: float
    backend_id: str
    request_id: str
    purpose: str


class Evaluator:
    """Only gateway from search logic to finite-shot sampling and accounting."""

    def __init__(
        self,
        hamiltonian: Hamiltonian,
        groups: tuple[MeasurementGroup, ...],
        backend: SamplingBackend,
        ledger: BudgetLedger,
        *,
        delta: float = 0.05,
        event_sink: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        if not groups:
            raise ValueError("the Hamiltonian must contain at least one measured term")
        self.hamiltonian = hamiltonian
        self.groups = groups
        self.backend = backend
        self.ledger = ledger
        self.delta = delta
        self.event_sink = event_sink
        self._stream_counter = itertools.count(1)
        self._streams: dict[str, EnergyEstimate] = {}
        self._stream_candidates: dict[str, str] = {}
        self._cache_streams: dict[tuple[str, str, str, str], str] = {}
        self.records: list[Evaluation] = []

    def new_stream(self, candidate: Candidate, *, use_cache: bool = True) -> EnergyEstimate:
        base_key = (
            candidate.genome.canonical_hash(),
            candidate.genome.parameter_hash(),
            self.backend.backend_id,
            self.backend.noise_id,
        )
        if use_cache and base_key in self._cache_streams:
            return self._streams[self._cache_streams[base_key]]
        index = next(self._stream_counter)
        stream_id = f"eval-{index:06d}-{uuid.uuid4().hex[:8]}"
        estimate = EnergyEstimate(
            stream_id=stream_id,
            parameter_hash=candidate.genome.parameter_hash(),
            estimate_index=index,
            identity_offset=self.hamiltonian.identity_offset,
            groups=self.groups,
            stats={group.group_id: GroupStats(group.group_id) for group in self.groups},
            delta=self.delta,
        )
        self._streams[stream_id] = estimate
        self._stream_candidates[stream_id] = candidate.candidate_id
        if use_cache:
            self._cache_streams[base_key] = stream_id
        return estimate

    def evaluate(
        self,
        candidate: Candidate,
        allocation: dict[str, int],
        *,
        purpose: str,
        rng: np.random.Generator,
        stream: EnergyEstimate | None = None,
        phase: str = "search",
        use_cache: bool = True,
    ) -> EnergyEstimate:
        stream = stream or self.new_stream(candidate, use_cache=use_cache and phase != "final")
        if stream.parameter_hash != candidate.genome.parameter_hash():
            raise ValueError("parameter changes require a new evaluation stream")
        groups = {group.group_id: group for group in self.groups}
        unknown = set(allocation) - set(groups)
        if unknown:
            raise KeyError(f"unknown measurement groups: {sorted(unknown)}")
        for group_id in sorted(allocation):
            shots = int(allocation[group_id])
            if shots <= 0:
                continue
            group = groups[group_id]
            request_id = f"req-{uuid.uuid4().hex}"
            self.ledger.reserve(request_id, shots, phase=phase, purpose=purpose)
            before_y = stream.stats[group_id].sum_y
            before_y2 = stream.stats[group_id].sum_y2
            try:
                counts = self.backend.sample(candidate.genome, group.basis, shots, rng)
                actual = sum(counts.values())
                if actual != shots:
                    raise RuntimeError(f"backend returned {actual} counts for {shots} requested shots")
                stream.stats[group_id].update(counts, group)
            except Exception:
                # Sampling may already have executed. Unknown consumption is charged
                # conservatively and the caller stops or marks the run failed.
                self.ledger.commit(request_id, None)
                raise
            self.ledger.commit(request_id, actual)
            record = Evaluation(
                parameter_hash=stream.parameter_hash,
                group_id=group_id,
                shots=actual,
                sum_y=stream.stats[group_id].sum_y - before_y,
                sum_y2=stream.stats[group_id].sum_y2 - before_y2,
                backend_id=self.backend.backend_id,
                request_id=request_id,
                purpose=purpose,
            )
            self.records.append(record)
            if self.event_sink:
                self.event_sink(
                    {
                        "type": "measurement",
                        "candidate_id": candidate.candidate_id,
                        "stream_id": stream.stream_id,
                        "group_id": group_id,
                        "basis": group.basis,
                        "shots": actual,
                        "purpose": purpose,
                        "phase": phase,
                        "spent": self.ledger.spent,
                    }
                )
        return stream

