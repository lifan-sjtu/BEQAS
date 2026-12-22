"""Persistent parameters for the tuple-based solver. All updates minimize loss."""
from dataclasses import dataclass, field
from copy import deepcopy
import math
import numpy as np
from beqas.quantum import spsa_learning_rates, spsa_update


@dataclass
class Trial:
    uid: int
    circuit: tuple
    ids: tuple
    parent: int | None = None
    moments: dict = field(default_factory=dict)
    steps: int = 0
    losses: list = field(default_factory=list)
    gradients: list = field(default_factory=list)
    training: int = 0

    @classmethod
    def create(cls, gates, uid=0):
        return cls(uid, tuple(gates), tuple(f"{uid}.{i}" for i in range(len(gates))))

    def child(self, uid, edits, reset=False):
        # edits are old indices or explicit new gates. A replacement always gets a new ID.
        circuit, ids = [], []
        for j, ref in enumerate(edits):
            old = isinstance(ref, int)
            circuit.append(self.circuit[ref] if old else tuple(ref))
            ids.append(self.ids[ref] if old else f"{uid}.{j}")
        if uid == self.uid or len(set(ids)) != len(ids):
            raise ValueError("duplicate identity")
        out = Trial(uid, tuple(circuit), tuple(ids), self.uid)
        if not reset:
            out.moments = deepcopy({k: v for k, v in self.moments.items() if k in ids})
            if any(i in ids for i in self.params):
                out.steps = self.steps
        return out

    @property
    def params(self):
        return {i: g[2] for i, g in zip(self.ids, self.circuit) if g[0].startswith("r")}

    def bind(self, values):
        return tuple(
            (*g[:2], values[i]) if i in values else g for i, g in zip(self.ids, self.circuit)
        )


class ParameterOptimizer:
    def __init__(self, method="spsa"):
        if method not in ("spsa", "reset", "adam"):
            raise ValueError(method)
        self.method = method

    def evaluations(self, count):
        return 2 * count if self.method == "adam" else 2 * int(count > 0)

    def step(self, trial, meter, rng, active=None, stage="trial"):
        keys = list(trial.params if active is None else active)
        cost = self.evaluations(len(keys)) * meter.batch
        if not keys or not meter.can(cost):
            return False
        theta = np.array([trial.params[k] for k in keys], float)

        def loss(x, role):
            bound = trial.bind(dict(zip(keys, map(float, x))))
            return meter.measure(trial.uid, bound, stage + role)[0]

        k = 1 if self.method == "reset" else trial.steps + 1
        if self.method == "adam":
            if meter.kind == "distribution":
                raise ValueError("nonlinear TV requires SPSA")
            grad = np.zeros_like(theta)
            for j in range(len(keys)):
                shift = np.zeros_like(theta)
                shift[j] = math.pi / 2
                grad[j] = (loss(theta + shift, "+") - loss(theta - shift, "-")) / 2
            for j, key in enumerate(keys):
                m, v, t = trial.moments.get(key, (0.0, 0.0, 0))
                t += 1
                m, v = 0.9 * m + 0.1 * grad[j], 0.999 * v + 0.001 * grad[j] ** 2
                trial.moments[key] = float(m), float(v), t
                theta[j] -= 0.09 * (m / (1 - 0.9**t)) / (math.sqrt(v / (1 - 0.999**t)) + 1e-8)
        else:
            a, c = spsa_learning_rates(k, a=0.09, c=0.18, offset=0)
            delta = rng.choice([-1.0, 1.0], size=len(keys))
            diff = loss(theta + c * delta, "+") - loss(theta - c * delta, "-")
            theta, grad = spsa_update(theta, diff, delta, a_k=a, c_k=c)
        trial.circuit = trial.bind(dict(zip(keys, map(float, theta))))
        trial.training += cost
        trial.steps += 1
        trial.gradients.append(
            dict(stage=stage, step=k, shots=cost, gradient=dict(zip(keys, map(float, grad))))
        )
        return True
