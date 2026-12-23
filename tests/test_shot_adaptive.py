import json
import math
from pathlib import Path

import numpy as np
import pytest

from beqas.optimization import ShotAdaptiveOptimizer, Trial
from beqas.search.meter import Meter
from experiments.objectives import SampledObjective


def example(name):
    return [
        json.loads(Path("examples", name, key + ".json").read_bytes())
        for key in ("task", "resources")
    ]


def test_shot_adaptive_step_is_costed_and_keeps_state():
    task, settings = example("pauli")
    obj = SampledObjective(task)
    obj.space(settings)
    trial = Trial.create([("ry", 0, math.pi / 2)])
    meter = Meter(obj, 4000, 7, 100)
    optimizer = ShotAdaptiveOptimizer(min_shots=64, max_shots=256)

    assert optimizer.step(trial, meter, np.random.default_rng(1))
    record = trial.gradients[-1]
    assert trial.steps == 1
    assert set(trial.shot_adaptive) == set(trial.params)
    assert sum(2 * shots for shots in record["shots_per_parameter"].values()) == (
        meter.ledger.spent
    )
    assert all(shots >= 64 for shots in record["shots_per_parameter"].values())
    assert all(shots <= 256 for shots in record["next_shots"].values())
    assert record["lipschitz"] == pytest.approx(2.0)
    assert meter.ledger.spent <= 4000
    assert meter.ledger.spent_final == 0

    # A child that retains the parameter inherits the adaptive statistics.
    kept = trial.child(1, [0])
    assert set(kept.shot_adaptive) == set(trial.shot_adaptive)
    assert kept.steps == trial.steps
    removed = trial.child(2, [("ry", 1, 0.0)])
    assert not removed.shot_adaptive and removed.steps == 0


def test_shot_adaptive_refuses_distribution_and_insufficient_budget():
    task, settings = example("bell")
    distribution = SampledObjective(
        {
            "version": 2,
            "n_qubits": 2,
            "objective": {"type": "distribution", "target": [0.5, 0.0, 0.0, 0.5]},
        }
    )
    distribution.space(settings)
    trial = Trial.create([("ry", 0, math.pi / 2)])
    meter = Meter(distribution, 1000, 7, 100)
    optimizer = ShotAdaptiveOptimizer(min_shots=64, max_shots=256)
    with pytest.raises(ValueError, match="distribution"):
        optimizer.step(trial, meter, np.random.default_rng(1))

    task, settings = example("pauli")
    obj = SampledObjective(task)
    obj.space(settings)
    trial = Trial.create([("ry", 0, math.pi / 2)])
    meter = Meter(obj, 300, 7, 30)
    expensive = ShotAdaptiveOptimizer(min_shots=256, max_shots=512)
    assert not expensive.step(trial, meter, np.random.default_rng(1))
    assert meter.ledger.spent == 0 and trial.steps == 0
