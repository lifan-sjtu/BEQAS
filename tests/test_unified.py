import json
import math
from pathlib import Path

import numpy as np
import pytest

from beqas.quantum import spsa_learning_rates, spsa_update
from experiments.solve_task import execute
from experiments.objectives import SampledObjective


def load(name):
    return json.loads(Path("configs",name+".json").read_bytes())


@pytest.mark.parametrize("case", ["bell","pauli","distribution","maxcut6"])
def test_shared_loop(case,tmp_path):
    task = load(case+".task")
    config = load("resources"+str(task["n_qubits"]))
    d = execute(task,config,tmp_path/"run")
    costs = d["costs"]
    assert 0<costs["spsa+"]==costs["spsa-"]
    assert costs["refine"]>0
    assert sum(costs.values())==d["spent"]<=config["budget"]
    assert costs["final"]==config["budget"]//10
    assert d["events"][-1]["purpose"]=="final"
    assert sum(sum(c.values()) for c in d["group_counts"].values())==d["final"]
    assert d["depth"]<=config["depth"] and d["two"]<=config["limit"]
    assert all(g in config["gates"] for g,*_ in d["gates"])
    assert d["qasm"].splitlines()[0]=="OPENQASM 2.0;"
    if case=="maxcut6":
        assert d["optimum"]==7 and d["value"]==7
    if case=="pauli":
        assert d["confirmed"]==pytest.approx(-2)
        assert d["ideal"]==pytest.approx(-2,abs=1e-9)
        assert d["optimum"]==pytest.approx(-2)
        assert d["distance"]<1e-9
        refines=[e for e in d["events"] if e["purpose"]=="refine"]
        assert any(len(set(e["allocation"].values()))>1 for e in refines)
        assert all(sum(e["allocation"].values())==64 for e in refines)
        signals=[e for e in d["events"] if e["purpose"].startswith("spsa")]
        assert {e["spsa_role"] for e in signals}=={"plus","minus"}
        for event in signals:
            assert event["spsa_step"]==1
            assert event["spsa_gain"]==pytest.approx(.09)
            assert event["spsa_perturbation"]==pytest.approx(.18)
            assert event["gradient_norm"]>=0
    if case in ("bell","distribution"):
        assert d["ideal"]>.95 and d["confirmed"]>.9


def test_spsa_schedule_and_update():
    a_1,c_1=spsa_learning_rates(1,a=.09,c=.18,offset=0)
    assert a_1==pytest.approx(.09)
    assert c_1==pytest.approx(.18)
    a_2,c_2=spsa_learning_rates(2,a=.09,c=.18,offset=0)
    assert a_2==pytest.approx(.09/2**.602)
    assert c_2==pytest.approx(.18/2**.101)
    with pytest.raises(ValueError):
        spsa_learning_rates(0)

    theta=np.array([.4,-.2])
    updated,gradient=spsa_update(
        theta,2.0,np.array([1.0,-1.0]),a_k=.1,c_k=.2,maximize=True
    )
    assert gradient==pytest.approx([5.0,-5.0])
    assert updated==pytest.approx([.9,-.7])
    minimized,_=spsa_update(
        theta,2.0,np.array([1.0,-1.0]),a_k=.1,c_k=.2,maximize=False
    )
    assert minimized==pytest.approx([-.1,.3])

    wrapped,_=spsa_update(
        np.array([math.pi-.05]),1.0,np.array([1.0]),a_k=10.0,c_k=.1
    )
    assert -math.pi<=wrapped[0]<=math.pi


def test_y_and_budget(tmp_path):
    task = load("pauli.task")
    task["objective"]["terms"] = [[1,"YI"]]
    task["objective"]["direction"] = "max"
    c = dict(load("resources2"),initial="1 0 1j 0",gates=["rz"],budget=500)
    result = execute(task,c,tmp_path/"y")
    assert result["confirmed"]==1
    with pytest.raises(ValueError):
        execute(load("pauli.task"),dict(c,steps=3,budget=499),tmp_path/"bad")


def test_invalid_distribution():
    t = load("distribution.task")
    for target in ([1,0], [1,0,-1,1], [0]*4):
        t["objective"]["target"]=target
        with pytest.raises(ValueError):
            SampledObjective(t)
