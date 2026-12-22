import numpy as np
from experiments.matrix import Kernel, problem, constraints, check
from experiments.v3_matrix import SPEC
from experiments.pooled import search, Entry, insert
from beqas.optimization import Trial


def test_dedup():
    pool = []
    for i in range(3):
        insert(pool, Entry(Trial.create([], i), i, 0.4, 100), 2)
    assert len(pool) == 1 and pool[0].shots == 300 and pool[0].loss == 1


def test_matched():
    starts = None
    for name in SPEC["matched"]:
        r = search(Kernel(problem("heisenberg", 4)), constraints(4, 10240, 0), name, SPEC)
        check(r, 10240)
        if starts is None:
            starts = r["initial"]
        if name != "coarse":
            assert r["initial"] == starts
        assert r["depth"] <= 10 and r["two"] <= 12
        assert len(r["race"]) <= 3
        for e in r["history"]:
            assert np.isclose(sum(e["prob"].values()), 1.0)
            assert np.isclose(sum(e["arm_prob"].values()), 1.0)
            assert len(e["pool"]) <= 8
            assert e["before"] + e["cost"] <= 9216
            if name == "no_restart":
                assert "restart" not in e["prob"]
            if name == "single":
                assert len(e["pool"]) == 1
        if name == "both":
            assert any(e["scores"] and e["prediction"] is not None for e in r["history"])


def test_repeat():
    def solve():
        return search(Kernel(problem("ghz", 6)), constraints(6, 10240, 6), "both", SPEC)

    a, b = solve(), solve()
    assert a["history"] == b["history"] and a["loss"] == b["loss"]


def test_update_freezes():
    from beqas.learning import Bandit
    import torch

    net = Bandit(7)
    net.optimizer.param_groups[0]["lr"] = 0.0
    before = [x.detach().clone() for x in net.net.parameters()]
    _, x, _, _ = net.choose([0.0] * 10, ["drop", "add"])
    net.update(x, 1.0)
    assert all(torch.equal(u, v) for u, v in zip(before, net.net.parameters()))
    for name in SPEC["controls"]:
        r = search(Kernel(problem("ising", 4)), constraints(4, 10240, 5), name, SPEC)
        check(r, 10240)
        if name == "locked_budget":
            assert all(
                max(e["scores"].values()) - min(e["scores"].values()) < 1e-10 for e in r["history"]
            )
        if name in ("classic", "uniform_short"):
            assert all(e["arm"] == "explore" for e in r["history"])
