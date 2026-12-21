from itertools import product
import pytest
from experiments.graph import model, score, decode, solve


@pytest.mark.parametrize("kind,opt", [("maxcut",2),("mis",1),("cover",2)])
def test_triangle(kind,opt):
    graph = "0 1\n1 2\n2 0"
    edges,q,z = model(kind,3,graph)
    values = {}
    for bits in map("".join,product("01",repeat=3)):
        value = score(bits,q)
        assert value == sum(v*(-1)**sum(int(bits[i]) for i in ix) for v,*ix in z)
        values[bits] = value
    for b in values:
        if values[b]==max(values.values()):
            assert decode(b,kind,edges)==opt
    data,ledger=solve(dict(kind=kind,n=3,graph=graph,budget=500,depth=3,limit=0,
                           gates=["ry","h"],edges=[],seed=3))
    assert data["optimum"]==opt and data["two"]==0 and data["depth"]<=3
    assert ledger.pending==0 and ledger.spent<=500 and sum(data["counts"].values())==50


def test_weight():
    assert score("01",model("maxcut",2,"0 1 3.5")[1])==3.5
    with pytest.raises(ValueError):
        model("maxcut",2,"0 1\n1 0")
