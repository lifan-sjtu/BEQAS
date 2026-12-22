import json
from pathlib import Path
import pytest
from experiments.joint import run


def example(name):
    return [
        json.loads(Path("examples", name, k + ".json").read_bytes()) for k in ("task", "resources")
    ]


@pytest.mark.parametrize("method", ["full", "adapt", "static", "random", "evolution", "fixed"])
def test_accounting(method):
    task, c = example("pauli")
    c.update(seed=0, budget=3000)
    r = run(task, c, method, batch=100)
    assert r["spent"] == 3000 and r["final"] == 300
    assert sum(x["shots"] for x in r["log"]) == 3000
    assert all(x["purpose"] == "final" for x in r["log"][-2:])
    assert all(x["purpose"] != "final" for x in r["log"][:-2])
    assert r["depth"] <= c["depth"] and r["two"] <= c["limit"]
    if method == "full":
        assert r["probe_shots"] and r["learning_seconds"] > 0
    if method == "adapt":
        assert any(x["purpose"] == "screen_shift" for x in r["log"])


def test_costed_diagnostic_and_intervention():
    task, c = example("pauli")
    c.update(seed=0, budget=3000)
    r = run(task, c, "full", batch=100)
    assert r["probe_shots"] == sum(e["shots"] for e in r["log"] if e["purpose"] == "probe")
    for h in r["history"]:
        if h["probe"]:
            assert h["probe"]["cost"] == 2 * 100 * h["probe"]["repeats"]
        if not h["forced"]:
            assert abs(sum(h["probabilities"].values()) - 1) < 1e-9


def test_small_remainder_and_adam():
    task, c = example("bell")
    c.update(budget=3001)
    r = run(task, c, "fixed", optimizer="adam", batch=100)
    assert r["spent"] <= 3001 and r["final"] == 300
    assert r["candidate"]["moments"]


def test_illegal_initial():
    task, c = example("bell")
    with pytest.raises(ValueError):
        run(task, c, initial=[("cx", 0, 0)])
