import json
from pathlib import Path
import numpy as np
import pytest

from experiments.device import Device
from experiments.solve_task import execute
from experiments.tasks import configuration
from experiments.synthesis import simulate
from experiments.hybrid import evolve
from beqas.search.pareto import front


def problem():
    task,res = [json.loads(Path("examples/pauli/"+k+".json").read_bytes()) for k in ("task","resources")]
    res.update(method="V5",budget=1280,device={"bias":0,"readout":0,"p1":0,"p2":0,"coherence":1e8})
    return task,res


def test_v5(tmp_path):
    task,res = problem()
    d = execute(task,res,tmp_path/"v5")
    assert d["spent"] == sum(d["costs"].values()) <= res["budget"]
    assert d["final"] == 128 and d["events"][-1]["noisy"]
    assert front(d["archive"]) == d["archive"]
    assert d["gates"] == d["archive"][0]["gates"]
    with pytest.raises(ValueError):
        configuration(task,dict(res,device={"readout":.9}))


@pytest.mark.parametrize("angle",[-.4,1.,7.])
def test_native(angle):
    task,res = problem()
    obj = Device(task)
    obj.space(res)
    g = (("h",0,None),("cx",0,1),("rz",1,angle),("cx",0,1))
    ops = obj.pulses(g)
    assert len(ops)==2 and ops[-1][0]=="zz"
    assert abs(np.vdot(simulate(2,obj.initial,g),evolve(obj.initial,2,ops,1,0)))**2 > 1-1e-9
    for group in obj.groups:
        p = obj.probabilities(g,group,False)
        assert np.allclose(p,obj.probabilities(g,group,True))
        obj.hw["readout"] = .5
        assert np.allclose(obj.probabilities(g,group,True),.25)
        obj.hw["readout"] = 0


def test_pareto_preserves_tradeoffs():
    rows = [dict(score=a,cost=b,robust=c) for a,b,c in
            [(1,3,.6),(.9,4,.5),(.8,2,.5),(.7,5,.9)]]
    assert front(rows)==[rows[0],rows[2],rows[3]]
