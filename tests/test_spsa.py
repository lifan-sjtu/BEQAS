import math

import numpy as np

from beqas.circuits import Candidate, GateSpec, Genome
from beqas.quantum.spsa import optimize_spsa


class _Group:
    group_id = "g0"


class _Ledger:
    spent = 0

    def can_reserve(self, cost, phase):
        return True


class _Estimate:
    def __init__(self, energy, standard_error):
        self.energy = energy
        self.standard_error = standard_error


class _Evaluator:
    def __init__(self):
        self.groups = (_Group(),)
        self.ledger = _Ledger()
        self.events = []
        self.event_sink = self.events.append

    def evaluate(self, candidate, allocation, *, purpose, rng, use_cache):
        return _Estimate(candidate.theta[0], 0.1)


def test_spsa_records_measurement_uncertainty_and_continues_global_step():
    candidate = Candidate.create(Genome(1, (GateSpec.rotation("ry", 0, 0.2),)))
    candidate = Candidate.from_dict({**candidate.to_dict(), "optimization_steps": 4})
    evaluator = _Evaluator()
    optimized, records = optimize_spsa(
        candidate,
        evaluator,
        np.random.default_rng(0),
        steps=1,
        shots_per_group=10,
        a=0.15,
        c=0.1,
    )
    record = records[0]
    expected_se = math.hypot(0.1, 0.1)
    assert record.step == 5
    assert record.difference_se == expected_se
    assert record.gradient_se == expected_se / (2 * record.c_k)
    assert record.gradient_snr == abs(record.energy_plus - record.energy_minus) / expected_se
    assert optimized.optimization_steps == 5
    signal = next(event for event in evaluator.events if event["type"] == "spsa_signal")
    assert signal["gradient_snr"] == record.gradient_snr
    assert signal["gradient_se"] == record.gradient_se
    assert signal["accepted"] is True


def test_spsa_pauses_when_signal_is_below_requested_snr():
    candidate = Candidate.create(Genome(1, (GateSpec.rotation("ry", 0, 0.2),)))
    evaluator = _Evaluator()
    optimized, records = optimize_spsa(
        candidate,
        evaluator,
        np.random.default_rng(0),
        steps=3,
        shots_per_group=10,
        min_snr=10.0,
    )
    assert len(records) == 1
    assert records[0].accepted is False
    assert optimized.theta == candidate.theta
    assert evaluator.events[-1]["accepted"] is False
