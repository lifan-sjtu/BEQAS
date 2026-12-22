import math
import numpy as np
import pytest
from beqas.optimization import Trial, ParameterOptimizer
from beqas.search.meter import Meter
from experiments.objectives import SampledObjective


class ExactFixture:
    batch = 1
    kind = "hamiltonian"

    def can(self, n):
        return n <= 2

    def measure(self, uid, circuit, role):
        return math.cos(circuit[0][2]), 0


@pytest.mark.parametrize("method", ["spsa", "adam", "reset"])
def test_minimum(method):
    t = Trial.create([("ry", 0, math.pi / 2)])
    opt = ParameterOptimizer(method)
    for _ in range(2):
        assert opt.step(t, ExactFixture(), np.random.default_rng(4))
    assert t.gradients[0]["gradient"]["0.0"] == pytest.approx(-1, abs=0.006)
    assert t.circuit[0][2] > math.pi / 2
    assert t.gradients[-1]["step"] == (1 if method == "reset" else 2)
    child = t.child(1, [("ry", 1, 0.0), 0])
    assert child.ids[1] == t.ids[0] and child.steps == 2
    child.moments.clear()
    assert bool(t.moments) == (method == "adam")
    replaced = t.child(2, [("rz", 0, 0.0)])
    assert not replaced.moments and not replaced.steps
    assert not t.child(3, [0], reset=True).steps


@pytest.mark.parametrize("direction,expected", [("max", -1), ("min", 1)])
def test_sign_freeze_and_budget(direction, expected):
    obj = SampledObjective(
        dict(
            version=2,
            n_qubits=2,
            objective=dict(type="hamiltonian", terms=[[1, "ZI"]], direction=direction, offset=0),
        )
    )
    obj.space(dict(initial="00", gates=["ry"], edges=[], limit=0, depth=2))
    t = Trial.create([("ry", 0, 0.0)])
    meter = Meter(obj, 500, 42, 200)
    assert meter.assess(t)[0] == expected
    assert not ParameterOptimizer().step(t, meter, meter.actions)
    assert meter.ledger.spent == 200
    assert meter.assess(t, "final")[0] == expected
    with pytest.raises(ValueError):
        meter.assess(t)
    assert sum(x["shots"] for x in meter.log) == 250
