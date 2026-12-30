import json
from pathlib import Path

import numpy as np
import pytest

from experiments.hybrid import apply, compile_design, evolve, fidelity, mps, prune, schedule
from experiments.objectives import SampledObjective
from experiments.synthesis import simulate, state


@pytest.mark.parametrize("n", [4, 6, 8])
def test_network_and_zz(n):
    initial = state("w", n)
    gates = [["ry", 1, .3], ["rx", 0, -.7], ["cx", n-1, 0], ["cz", 1, 3],
             ["swap", 2, 0], ["y", 1, None], ["rz", 2, .2], ["t", 0, None]]
    ref = simulate(n, initial, gates)
    sites = mps(initial, n)
    for gate in gates:
        sites = apply(sites, gate)
    assert fidelity(sites, mps(ref, n)) > 1-1e-10
    ops = schedule(gates, 2)
    assert abs(np.vdot(ref, evolve(initial, n, ops, 2, 0)))**2 > 1-1e-10
    assert abs(np.vdot(ref, evolve(initial, n, ops, 2, .1)))**2 < .999
    compact, _ = prune(initial, n, gates, 0)
    assert abs(np.vdot(ref, simulate(n, initial, compact)))**2 > 1-1e-10


def test_guard_and_topology():
    task, resources = [json.loads(Path("examples/pauli/"+k+".json").read_bytes())
                       for k in ("task","resources")]
    obj = SampledObjective(task)
    gates = [["rz",0,.6],["h",0,None],["cx",0,1],["h",1,None],["h",1,None]]
    body = dict(task=task, resources=resources, gates=gates)
    result = compile_design(obj, body)
    assert result["gates"] == gates[1:3]
    assert result["zz_us"] == .125
    assert result["after"]["value"] == pytest.approx(result["before"]["value"])
    assert compile_design(obj, dict(body, gates=[["rz",0,.1]]))["gates"] == []
    with pytest.raises(ValueError):
        compile_design(obj, dict(body, mhz=0))
    with pytest.raises(ValueError):
        compile_design(obj, dict(body, resources=dict(resources, edges=[])))


def test_approximation_is_global():
    initial = state("zero", 4)
    gates = [["ry", i, .15] for i in range(4)]
    compact, _ = prune(initial, 4, gates, .01)
    assert len(compact) == 3
    assert abs(np.vdot(simulate(4, initial, gates), simulate(4, initial, compact)))**2 >= .99
