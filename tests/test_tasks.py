import json
from pathlib import Path

import pytest
from experiments.tasks import pack, compile_task, configuration
from experiments.graph import score


def test_task_contract():
    task = pack(json.loads(Path("configs/maxcut-agent.json").read_bytes()))
    resources = json.loads(Path("configs/resources6.json").read_bytes())
    assert score("011001",compile_task(task)[1])==7
    with pytest.raises(ValueError):
        configuration(task,dict(resources,key="unexpected"))
    with pytest.raises(ValueError):
        compile_task(dict(task,answer="011001"))
    task["objective"]["terms"][0][0] *= -1
    with pytest.raises(ValueError):
        compile_task(task)


def test_resource_ceiling():
    task = pack(json.loads(Path("configs/maxcut-agent.json").read_bytes()))
    resources = json.loads(Path("configs/resources6.json").read_bytes())
    relaxed = dict(resources, budget=1000000, steps=10, depth=64, limit=256)
    assert configuration(task, relaxed)["budget"] == 1000000
    with pytest.raises(ValueError):
        configuration(task, dict(relaxed, budget=1000001))
    with pytest.raises(ValueError):
        configuration(task, dict(relaxed, steps=11))


def test_binary():
    task = pack(dict(n=2,decoder="binary",graph="",offset=2,terms="1 ZI\n-2 ZZ",direction="min",issue=""))
    q = compile_task(task)[1]
    assert [score(b,q) for b in ("00","01","10","11")]==[-1,-5,-3,1]
