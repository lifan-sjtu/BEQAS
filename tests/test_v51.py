import numpy as np
import pytest
from experiments.device import Device, CAL
from experiments.tasks import configuration
from experiments.solve_task import execute


def inputs():
    task = dict(version=2,n_qubits=4,objective=dict(type="hamiltonian",direction="max",
                terms=[[-.5,"ZZII"],[-.5,"IZZI"]],offset=1))
    cfg = dict(initial="zero",gates=["h","ry","rz","cx"],edges=[[0,1],[1,2],[2,3]],
               method="V5",adaptive=True,profile="guadalupe",budget=1280,depth=10,limit=6,seed=1)
    return task,cfg


def test_adaptive(tmp_path):
    task,cfg = inputs()
    r = execute(task,cfg,tmp_path/"run")
    assert r["route"]=="digital" and r["analog_trials"]==0 and r["local_trials"]>0
    assert r["calibration"]["backend"]=="ibmq_guadalupe"
    assert r["spent"]==1280
    with pytest.raises(ValueError):
        configuration(task,dict(cfg,edges=[[0,2]]))
    task["objective"]["terms"] = [[1,"XXII"]]
    obj = Device(task)
    obj.space(cfg)
    assert not obj.diagonal and obj.route=="hybrid"


def test_readout_and_phase():
    task,cfg = inputs()
    obj = Device(task)
    obj.space(cfg)
    p = obj.probabilities([],obj.groups[0],True)
    assert np.isclose(p[0],np.prod([1-q["readout"] for q in CAL["qubits"][:4]]))
    cfg["adaptive"] = False
    obj.space(cfg)
    a = [("h",0,None)]
    b = a + [("cx",0,1),("rz",1,.86),("cx",0,1)]
    def probs(g):
        return obj.probabilities(g,obj.groups[0],False)
    assert np.allclose(probs(a),probs(b))
    assert not np.allclose(probs(a+a),probs(b+a))
    assert len(obj.pulses(b))==2
    obj.stress=2
    assert obj.probabilities([],obj.groups[0],True)[0] < p[0]
