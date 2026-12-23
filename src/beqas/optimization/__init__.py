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
    shot_adaptive: dict = field(default_factory=dict)
    spsa_state: dict = field(default_factory=dict)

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
            out.shot_adaptive = deepcopy(
                {k: v for k, v in self.shot_adaptive.items() if k in ids}
            )
            out.spsa_state = deepcopy(
                {k: v for k, v in self.spsa_state.items() if k in ids}
            )
            if any(i in ids for i in self.params):
                out.steps = self.steps
        return out

    @staticmethod
    def _param_index(gate):
        """Return the angle position for supported single/two-qubit rotations."""
        if gate[0] in ("rxx", "ryy", "rzz"):
            return 3
        if gate[0] in ("rx", "ry", "rz"):
            return 2
        return None

    @property
    def params(self):
        out = {}
        for i, g in zip(self.ids, self.circuit):
            index = self._param_index(g)
            if index is not None and index < len(g):
                out[i] = float(g[index])
        return out

    def bind(self, values):
        out = []
        for i, g in zip(self.ids, self.circuit):
            index = self._param_index(g)
            if index is not None and i in values and index < len(g):
                out.append((*g[:index], float(values[i]), *g[index + 1 :]))
            else:
                out.append(g)
        return tuple(out)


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


class ShotAdaptiveOptimizer:
    """iCANS1-style parameter-shift descent with per-parameter shot control.

    Adapted from the algorithm described by PennyLane's
    ``ShotAdaptiveOptimizer``: running averages of the gradient and its
    finite-shot variance decide how many shots each parameter receives next.
    Every circuit evaluation is charged through ``Meter``; the final-confirm
    reserve is never touched.
    """

    def __init__(
        self,
        *,
        min_shots: int = 64,
        max_shots: int = 8192,
        mu: float = 0.99,
        bias: float = 1e-6,
        stepsize: float = 0.07,
    ) -> None:
        if min_shots < 2 or max_shots < min_shots:
            raise ValueError("require 2 <= min_shots <= max_shots")
        if not 0.0 < mu < 1.0:
            raise ValueError("mu must be in (0, 1)")
        if bias < 0.0 or stepsize <= 0.0:
            raise ValueError("bias and stepsize must be non-negative")
        self.min_shots = int(min_shots)
        self.max_shots = int(max_shots)
        self.mu = float(mu)
        self.bias = float(bias)
        self.stepsize = float(stepsize)

    def _lipschitz(self, meter) -> float:
        if meter.kind == "state":
            return 2.0
        hamiltonian = getattr(meter.obj, "hamiltonian", None)
        if hamiltonian is None:
            raise ValueError("shot-adaptive optimization requires a Hamiltonian or state target")
        terms = list(hamiltonian.terms)
        value = sum(abs(term.coefficient) for term in terms if not term.is_identity)
        return max(1e-12, value)

    @staticmethod
    def _floor(meter, min_shots: int) -> int:
        return max(min_shots, 2 * len(meter.obj.groups))

    @staticmethod
    def _fit(shots: list[int], available: int, floor: int) -> list[int] | None:
        count = len(shots)
        if available < 2 * count * floor:
            return None
        limit = available // 2
        if sum(shots) > limit:
            ratio = limit / sum(shots)
            shots = [max(floor, int(shot * ratio)) for shot in shots]
        while sum(shots) > limit:
            index = max(range(count), key=lambda i: shots[i])
            if shots[index] <= floor:
                return None
            shots[index] -= 1
        return shots

    def step(self, trial, meter, rng, active=None, stage="adaptive") -> bool:
        if meter.kind == "distribution":
            raise ValueError("distribution targets require SPSA, not shot-adaptive gradients")
        keys = list(trial.params if active is None else active)
        if not keys:
            return False
        floor = self._floor(meter, self.min_shots)
        if self.max_shots < floor:
            raise ValueError(f"max_shots must be at least {floor} for this objective")
        shots = []
        states = {}
        for key in keys:
            state = dict(
                trial.shot_adaptive.get(
                    key, dict(shots=floor, chi=0.0, xi=0.0, updates=0)
                )
            )
            state["shots"] = max(floor, int(state.get("shots", floor)))
            if state["shots"] > self.max_shots:
                state["shots"] = self.max_shots
            states[key] = state
            shots.append(state["shots"])
        available = meter.ledger.remaining_search
        fitted = self._fit(shots, available, floor)
        if fitted is None:
            return False
        shots = fitted
        cost = 2 * sum(shots)

        lipschitz = self._lipschitz(meter)
        if self.stepsize >= 2.0 / lipschitz:
            raise ValueError(f"stepsize must be less than {2.0 / lipschitz:g}")
        theta = np.array([trial.params[key] for key in keys], float)
        gradient = np.zeros(len(keys), dtype=float)
        variance = np.zeros(len(keys), dtype=float)
        for j, key in enumerate(keys):
            shift = np.zeros(len(keys), dtype=float)
            shift[j] = math.pi / 2
            plus = trial.bind(dict(zip(keys, map(float, theta + shift))))
            minus = trial.bind(dict(zip(keys, map(float, theta - shift))))
            loss_plus, se_plus = meter.measure(trial.uid, plus, stage + "+", total=shots[j])
            loss_minus, se_minus = meter.measure(trial.uid, minus, stage + "-", total=shots[j])
            gradient[j] = (loss_plus - loss_minus) / 2.0
            # Loss estimates are independent given separate shot draws.
            variance[j] = (se_plus**2 + se_minus**2) / 4.0

        for j, key in enumerate(keys):
            state = states[key]
            previous = int(state.get("updates", 0))
            state["chi"] = self.mu * float(state.get("chi", 0.0)) + (1 - self.mu) * gradient[j]
            state["xi"] = self.mu * float(state.get("xi", 0.0)) + (1 - self.mu) * variance[j]
            correction = 1.0 - self.mu ** (previous + 1)
            chi = state["chi"] / correction
            xi = state["xi"] / correction
            numerator = 2.0 * lipschitz * self.stepsize * xi
            denominator = (2.0 - lipschitz * self.stepsize) * (
                chi * chi + self.bias * self.mu**previous
            )
            proposed = math.ceil(numerator / denominator) if denominator > 0 else self.max_shots
            state["shots"] = int(
                min(self.max_shots, max(floor, proposed))
            )
            state["updates"] = previous + 1
            trial.shot_adaptive[key] = state

        theta = (theta - self.stepsize * gradient + math.pi) % (2 * math.pi) - math.pi
        step = trial.steps + 1
        trial.circuit = trial.bind(dict(zip(keys, map(float, theta))))
        trial.training += cost
        trial.steps = step
        trial.gradients.append(
            dict(
                stage=stage,
                step=step,
                shots=cost,
                shots_per_parameter=dict(zip(keys, map(int, shots))),
                next_shots=dict(zip(keys, [int(states[key]["shots"]) for key in keys])),
                gradient=dict(zip(keys, map(float, gradient))),
                gradient_variance=dict(zip(keys, map(float, variance))),
                gradient_se=dict(zip(keys, map(lambda value: math.sqrt(value), variance))),
                lipschitz=lipschitz,
            )
        )
        return True


__all__ = ["Trial", "ParameterOptimizer", "ShotAdaptiveOptimizer", "AdaptiveSPSA"]


from .adaptive import AdaptiveSPSA
