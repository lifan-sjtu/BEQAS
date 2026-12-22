"""Synthetic channel adapter, never hardware calibration data."""
import math
import numpy as np
import deepquantum as dq
import torch
from experiments.objectives import SampledObjective
from experiments.synthesis import TWO, resources


def compile_native(gates, cfg):
    out = []
    for name, a, b in gates:
        if name == "swap":
            out.extend([("cx", a, b), ("cx", b, a), ("cx", a, b)])
        else:
            out.append((name, a, b))
    for name, a, b in out:
        if name not in cfg["gates"] or not 0 <= a < cfg["n"]:
            raise ValueError("native gate")
        if name in TWO and [a, b] not in cfg["edges"]:
            raise ValueError("directed hardware edge")
    d, k = resources(out, cfg["n"])
    if d > cfg["depth"] or k > cfg["limit"]:
        raise ValueError("compiled resources")
    return out, d, k


class Channels(SampledObjective):
    def __init__(self, task, strength):
        super().__init__(task)
        if not 0 <= strength <= 1:
            raise ValueError("strength")
        self.p = strength
        self.cfg = None

    def space(self, c):
        self.cfg = c
        return super().space(c)

    @torch.no_grad()
    def sample(self, circuit, group, shots, rng):
        gates, _, _ = compile_native(circuit, self.cfg)
        if self.p == 0:
            return super().sample(gates, group, shots, rng)
        state = torch.tensor(self.initial, dtype=torch.cfloat)
        sim = dq.QubitCircuit(
            self.n, init_state=state[:, None] @ state.conj()[None, :], den_mat=True
        )
        angle = math.asin(math.sqrt(self.p))
        for name, a, b in gates:
            if name in TWO or name.startswith("r"):
                getattr(sim, name)(a, b)
            else:
                getattr(sim, name)(a)
            for wire in (a, b) if name in TWO else (a,):
                sim.depolarizing(wire, angle)
                sim.amp_damp(wire, angle)
                sim.phase_damp(wire, angle)
        for i, b in enumerate(group.basis):
            if b == "Y":
                sim.rz(i, -math.pi / 2)
            if b in "XY":
                sim.h(i)
        rho = sim().reshape(2**self.n, -1).numpy()
        if self.kind == "state":
            # A binary projection measurement with symmetric readout noise.
            p = float(np.vdot(self.target, rho @ self.target).real)
            yes = int(rng.binomial(shots, np.clip(self.p + (1 - 2 * self.p) * p, 0.0, 1.0)))
            return {"hit": yes, "miss": shots - yes}
        p = np.maximum(0.0, rho.diagonal().real.astype(float))
        for q in range(self.n):
            p = (1 - self.p) * p + self.p * p[np.arange(len(p)) ^ (1 << q)]
        return {
            format(i, f"0{self.n}b"): int(v)
            for i, v in enumerate(rng.multinomial(shots, p / p.sum()))
            if v
        }
