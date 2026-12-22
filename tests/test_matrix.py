import numpy as np
from experiments.matrix import CFG, Kernel, problem, constraints, job
from experiments.synthesis import simulate


def test_kernels():
    for n in CFG["sizes"]:
        for name in CFG["tasks"]:
            obj = Kernel(problem(name, n))
            obj.space(dict(constraints(n, 10240, 0), n=n))
            circuit = tuple(
                [("ry", q, 0.37 * (q + 1)) for q in range(n)]
                + [("cx", n - 1, 0), ("rz", 1, 0.5), ("cx", 1, 2)]
            )
            for group in obj.groups:
                v = simulate(n, obj.initial, list(circuit) + obj.bases[group.group_id])
                expected = abs(np.vdot(obj.target, v)) ** 2 if obj.kind == "state" else abs(v) ** 2
                assert np.allclose(obj.probabilities(circuit, group), expected, atol=2e-6)


def test_terminal_channels():
    import torch
    import deepquantum as dq
    import math

    for name in ("ising", "ghz"):
        n = 4
        p = 0.02
        obj = Kernel(problem(name, n), p)
        obj.space(dict(constraints(n, 10240, 0), n=n))
        circuit = (("ry", 0, 0.7), ("cx", 0, 1), ("cx", 1, 2), ("cx", 2, 3), ("rz", 1, 0.36))
        v = torch.tensor(simulate(n, obj.initial, circuit), dtype=torch.cfloat)
        for group in obj.groups:
            sim = dq.QubitCircuit(n, init_state=v, den_mat=True)
            for i in range(n):
                for channel in (sim.depolarizing, sim.amp_damp, sim.phase_damp):
                    channel(i, math.asin(math.sqrt(p)))
            for _, i, _ in obj.bases[group.group_id]:
                sim.h(i)
            rho = sim().detach().numpy().reshape(16, 16)
            if name == "ghz":
                expected = p + (1 - 2 * p) * np.vdot(obj.target, rho @ obj.target).real
            else:
                expected = rho.diagonal().real
                for i in range(n):
                    expected = (1 - p) * expected + p * expected[np.arange(16) ^ (1 << i)]
            assert np.allclose(obj.probabilities(circuit, group), expected, atol=2e-6)


def test_scheduler_feedback_and_mask():
    from beqas.learning.scheduler import Scheduler

    s = Scheduler()
    rng = np.random.default_rng(3)
    arms = ["train", "explore"]
    x = [1.0] * 8
    _, before, _ = s.choose(x, arms, rng)
    s.feedback("explore", x, 1.0)
    _, after, _ = s.choose(x, arms, rng)
    assert after["explore"] > before["explore"] and "probe" not in after
    assert Scheduler(s.export()).choose(x, arms, rng)[1] == after


def test_dynamic_packages():
    from experiments.adaptive import solve
    from experiments.matrix import check
    from beqas.learning.scheduler import COST

    for method in ("v2", "static_v2", "no_guard", "no_signal", "no_policy_v2"):
        r = solve(
            Kernel(problem("ising", 4)), constraints(4, 10240, 7), 256, method, None, 1.0, True
        )
        check(r, 10240)
        assert r["probe_shots"] <= 0.08 * 10240
        for h in r["history"]:
            assert h["cost"] == COST[h["arm"]] * 256
            assert np.isclose(sum(h["arm_probs"].values()), 1)
            if h["guard"]:
                assert h["action"] not in ("drop", "train")
