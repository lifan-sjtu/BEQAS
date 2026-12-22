"""Compiled DeepQuantum CPU kernels for the restricted formal protocol."""
from functools import lru_cache
import math
import numpy as np
import torch
import deepquantum as dq
from experiments.objectives import SampledObjective


@lru_cache(None)
def gates():
    matrices = {}
    with torch.no_grad():
        for name in ("h", "ry", "rz", "cx"):
            c = dq.QubitCircuit(2 if name == "cx" else 1)
            if name == "h":
                c.h(0)
            elif name == "cx":
                c.cx(0, 1)
            else:
                getattr(c, name)(0, math.pi)
            u = c.get_unitary().detach().cpu().numpy().astype(complex)
            # Remove single precision residue at pi.
            u.real[abs(u.real) < 1e-6] = 0
            u.imag[abs(u.imag) < 1e-6] = 0
            matrices[name] = u
    return matrices


@lru_cache(512)
def permutation(n, a, b):
    i = np.arange(1 << n)
    control = (i >> (n - 1 - a)) & 1
    target = (i >> (n - 1 - b)) & 1
    dest = np.argmax(abs(gates()["cx"]), axis=0)[2 * control + target]
    return i ^ ((control ^ (dest >> 1)) << (n - 1 - a)) ^ ((target ^ (dest & 1)) << (n - 1 - b))


def terminal(probabilities, basis, p):
    """Independent terminal channels before basis rotation, no readout here."""
    shrink = (1 - 4 * p / 3) * (1 - p)
    out = probabilities
    for i, axis in enumerate(basis):
        bias = p if axis == "Z" else 0.0
        m = (
            np.array(
                [[1 + shrink + bias, 1 - shrink + bias], [1 - shrink - bias, 1 + shrink - bias]]
            )
            / 2
        )
        out = (m @ out.reshape(-1, 2, 1 << (len(basis) - 1 - i))).reshape(-1)
    return out


def apply(v, n, gate):
    name, a, b = gate
    if name == "cx":
        return v[permutation(n, a, b)]
    u = gates()[name]
    if name != "h":
        u = math.cos(b / 2) * np.eye(2) + math.sin(b / 2) * u
    r = v.reshape(-1, 2, 1 << (n - 1 - a))
    return (u @ r).reshape(-1)


class Kernel(SampledObjective):
    """No exact observable is returned. Caching amplitudes never caches samples."""

    def __init__(self, task, noise=0.0):
        super().__init__(task)
        self.noise = noise
        self.bases = {}
        self.strings = [format(i, f"0{self.n}b") for i in range(1 << self.n)]
        self.cache = {}
        for g in self.groups:
            rotations = []
            for i, p in enumerate(g.basis):
                if p == "Y":
                    rotations.append(("rz", i, -math.pi / 2))
                if p in "XY":
                    rotations.append(("h", i, None))
            self.bases[g.group_id] = rotations

    def space(self, c):
        self.cache.clear()
        if not set(c["gates"]) <= set(gates()):
            raise ValueError("unsupported compiled gate")
        return super().space(c)

    def probabilities(self, circuit, group):
        v = self.initial
        for gate in circuit:
            v = apply(v, self.n, gate)
        p = self.noise
        if self.kind == "state":
            hit = min(1.0, float(abs(np.vdot(self.target, v)) ** 2 / np.vdot(v, v).real))
            if p:
                if self.task["objective"]["target"] != "ghz":
                    raise ValueError("noisy projector supports GHZ only")
                diag = terminal(abs(v) ** 2, "Z" * self.n, p)
                coherence = ((1 - 4 * p / 3) * (1 - p)) ** self.n
                hit = (
                    0.5 * (diag[0] + diag[-1]) + coherence * (v[0] * v[-1].conjugate()).real
                ) / np.vdot(v, v).real
            return p + (1 - 2 * p) * hit
        for gate in self.bases[group.group_id]:
            v = apply(v, self.n, gate)
        probs = abs(v) ** 2
        if p:
            probs = terminal(probs, group.basis, p)
            for q in range(self.n):
                probs = (1 - p) * probs + p * probs[np.arange(len(probs)) ^ (1 << q)]
        return probs / probs.sum()

    def sample(self, circuit, group, shots, rng):
        key = (circuit, group.group_id)
        if key not in self.cache:
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[key] = self.probabilities(circuit, group)
        p = self.cache[key]
        if self.kind == "state":
            hit = int(rng.binomial(shots, p))
            return {"hit": hit, "miss": shots - hit}
        v = rng.multinomial(shots, p)
        return {self.strings[i]: int(v[i]) for i in np.flatnonzero(v)}
