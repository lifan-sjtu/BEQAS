import json
import math
from pathlib import Path

import numpy as np
import pytest

from beqas.learning import DQASPolicy, run_dqas
from experiments.objectives import SampledObjective


def example(name):
    return [
        json.loads(Path("examples", name, key + ".json").read_bytes())
        for key in ("task", "resources")
    ]


def test_dqas_policy_reinforce_update():
    policy = DQASPolicy(layers=2, actions=3, learning_rate=1.0, seed=1)
    assert np.allclose(policy.probabilities(), 1 / 3)
    choice = (0, 2)
    policy.update(choice, 1.0)
    assert policy.logits[0, 0] == pytest.approx(2 / 3)
    assert policy.logits[0, 1] == pytest.approx(-1 / 3)
    assert policy.logits[1, 2] == pytest.approx(2 / 3)
    assert policy.logits[1, 0] == pytest.approx(-1 / 3)
    assert policy.best() == choice
    assert policy.snapshot()["best"] == list(choice)
    with pytest.raises(ValueError):
        policy.update((0,), 1.0)


def test_run_dqas_is_costed_and_freezes_final_reserve():
    task, settings = example("bell")
    settings = dict(settings, budget=1200)
    obj = SampledObjective(task)
    result = run_dqas(
        obj,
        settings,
        layers=2,
        batch=40,
        inner_steps=0,
        seed=0,
        max_steps=3,
    )
    assert result["method"] == "dqas"
    assert result["spent"] <= 1200
    assert result["final"] == 120
    assert sum(entry["shots"] for entry in result["log"]) == result["spent"]
    assert all(
        entry["purpose"] != "final" for entry in result["log"][:-1]
    )
    assert result["log"][-1]["purpose"] == "final"
    assert result["candidate"]["ids"]
    assert result["best_choice"] and len(result["best_choice"]) == 2
    assert {"step", "choice", "loss", "reward"} <= set(result["history"][0])


def test_default_op_pool_and_illegal_pool():
    task, settings = example("bell")
    obj = SampledObjective(task)
    result = run_dqas(
        obj,
        dict(settings, budget=600),
        layers=1,
        batch=20,
        inner_steps=0,
        seed=0,
        max_steps=1,
    )
    assert result["spent"] <= 600
    with pytest.raises(ValueError, match="disallowed"):
        run_dqas(
            obj,
            dict(settings, budget=600),
            layers=1,
            batch=20,
            inner_steps=0,
            op_pool=[("x", 0, None)],
        )
