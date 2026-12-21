import numpy as np
import pytest
from experiments.synthesis import solve, state, simulate, SINGLE, TWO


def test_complex_input_and_gates():
    v = state("1 0 i 0",2)
    assert np.allclose(simulate(2,v,[("swap",0,1)]), state("1 i 0 0",2))
    gates = [(g,0,1 if g in TWO else .2 if g.startswith("r") else None) for g in sorted(TWO|SINGLE)]
    assert np.isclose(np.linalg.norm(simulate(2,v,gates)),1)
    with pytest.raises(ValueError):
        state("0 0 0 0",2)


def test_directed_bell():
    cfg = dict(n=2, initial="zero", target="ghz", gates=["h","cx"], edges=[[1,0]],
               seed=42, depth=2, limit=1, budget=1000)
    d, ledger = solve(cfg)
    assert d["fidelity"] == pytest.approx(1)
    assert d["gates"] == (("h",1,None),("cx",1,0))
    assert ledger.spent_final == 100 and ledger.spent <= 1000
    for _, _, gates in d["trace"]:
        assert all(g[0]=="h" or g==("cx",1,0) for g in gates)
