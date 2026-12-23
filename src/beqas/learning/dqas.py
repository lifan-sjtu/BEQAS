"""DQAS-style differentiable architecture search on the sampled BEQAS path.

The policy is a per-layer categorical distribution over an explicit operation
pool.  Architectures are sampled, evaluated through ``Meter`` (and therefore
DeepQuantum), and updated with a REINFORCE score-function estimator.  No exact
state vector or probability is exposed to the search.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

import numpy as np

from beqas.optimization import ParameterOptimizer, Trial
from beqas.search.meter import Meter


TWO = {"cx", "cz", "swap"}


def _resources(gates, n: int) -> tuple[int, int]:
    layers = [0] * n
    for name, a, b in gates:
        wires = (a, b) if name in TWO else (a,)
        depth = 1 + max(layers[q] for q in wires)
        for q in wires:
            layers[q] = depth
    return max(layers, default=0), sum(g[0] in TWO for g in gates)


def default_op_pool(objective, cfg) -> list[tuple]:
    """Enumerate the legal single gates and directed two-qubit gates."""
    n = int(cfg["n"])
    allowed = cfg["gates"]
    pool: list[tuple] = []
    for name in allowed:
        if name in TWO:
            pool.extend((name, int(a), int(b)) for a, b in cfg["edges"])
        else:
            parameter = 0.0 if name.startswith("r") else None
            pool.extend((name, q, parameter) for q in range(n))
    if not pool:
        raise ValueError("empty operation pool")
    return pool


@dataclass
class DQASPolicy:
    layers: int
    actions: int
    learning_rate: float = 0.1
    rng: np.random.Generator | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.layers < 1 or self.actions < 1:
            raise ValueError("layers and actions must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.rng is None:
            self.rng = np.random.default_rng([self.seed, 917])
        self.logits = np.zeros((self.layers, self.actions), dtype=float)

    def probabilities(self) -> np.ndarray:
        shifted = self.logits - self.logits.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        return weights / weights.sum(axis=1, keepdims=True)

    def sample(self) -> tuple[int, ...]:
        probs = self.probabilities()
        return tuple(int(self.rng.choice(self.actions, p=row)) for row in probs)

    def update(self, choice: tuple[int, ...], reward: float) -> float:
        """Apply one REINFORCE step; returns the policy loss (negative reward)."""
        if len(choice) != self.layers:
            raise ValueError("choice length does not match layers")
        probs = self.probabilities()
        log_probability = 0.0
        for layer, action in enumerate(choice):
            if not 0 <= action < self.actions:
                raise ValueError("action index out of range")
            log_probability += math.log(max(probs[layer, action], 1e-12))
            onehot = np.zeros(self.actions, dtype=float)
            onehot[action] = 1.0
            self.logits[layer] += self.learning_rate * float(reward) * (onehot - probs[layer])
        return -float(reward) * log_probability

    def best(self) -> tuple[int, ...]:
        return tuple(int(value) for value in np.argmax(self.logits, axis=1))

    def snapshot(self) -> dict:
        return {
            "logits": self.logits.tolist(),
            "probabilities": self.probabilities().tolist(),
            "best": list(self.best()),
        }


def run_dqas(
    objective,
    settings,
    *,
    layers: int = 4,
    batch: int = 80,
    inner_steps: int = 1,
    learning_rate: float = 0.1,
    seed: int = 42,
    objective_optimizer: str = "spsa",
    op_pool: list[tuple] | None = None,
    max_steps: int = 10000,
) -> dict:
    """Search a fixed-depth DQAS architecture with charged finite-shot samples."""
    start = perf_counter()
    cfg = dict(settings)
    # Resource files omit ``n``; the objective owns the qubit count.
    cfg.setdefault("n", int(objective.n))
    cfg["edges"] = [tuple(edge) for edge in cfg["edges"]]
    objective.space(cfg)
    pool = list(op_pool) if op_pool is not None else default_op_pool(objective, cfg)
    if not pool:
        raise ValueError("empty operation pool")
    for name, *rest in pool:
        if name not in cfg["gates"]:
            raise ValueError("operation pool contains a disallowed gate")
        if name in TWO:
            if len(rest) != 2 or (rest[0], rest[1]) not in set(cfg["edges"]):
                raise ValueError("operation pool contains an illegal two-qubit gate")
        elif len(rest) != 2 or not 0 <= rest[0] < int(cfg["n"]):
            raise ValueError("operation pool contains an illegal single-qubit gate")
    meter = Meter(objective, cfg["budget"], cfg["seed"], batch)
    ledger = meter.ledger
    policy = DQASPolicy(layers, len(pool), learning_rate=learning_rate, seed=seed)
    architecture_rng = np.random.default_rng([seed, 313])
    optimizer = ParameterOptimizer(objective_optimizer)
    baseline = 0.0
    history: list[dict] = []
    best = None
    trace: list[list[float]] = []
    uid = 0

    while len(history) < max_steps and meter.can(batch + 2 * batch):
        uid += 1
        choice = policy.sample()
        gates = tuple(pool[index] for index in choice)
        trial = Trial.create(gates, uid=uid)
        depth, two = _resources(trial.circuit, int(cfg["n"]))
        if depth > cfg["depth"] or two > cfg["limit"]:
            history.append(
                dict(step=uid, choice=list(choice), gates=[list(g) for g in gates], legal=False)
            )
            continue
        if inner_steps and trial.params:
            for _ in range(inner_steps):
                step_cost = optimizer.evaluations(len(trial.params)) * batch
                if not meter.can(step_cost + batch):
                    break
                optimizer.step(trial, meter, architecture_rng, stage="dqas-arm")
                if not meter.can(batch):
                    break
        loss, se = meter.assess(trial, "dqas")
        reward = baseline - loss
        policy_loss = policy.update(choice, reward)
        baseline = 0.9 * baseline + 0.1 * loss
        row = dict(
            step=uid,
            choice=list(choice),
            gates=[list(g) for g in gates],
            loss=loss,
            se=se,
            reward=reward,
            baseline=baseline,
            policy_loss=policy_loss,
            shots=ledger.spent,
            probabilities=policy.probabilities().tolist(),
            params={key: value for key, value in trial.params.items()},
        )
        history.append(row)
        trace.append([ledger.spent, loss])
        if best is None or loss < best[0]:
            best = (loss, trial, choice)

    if best is None:
        raise RuntimeError("no DQAS candidate could be evaluated within the budget")
    best_loss, best_trial, best_choice = best
    if ledger.remaining_search >= 2 * len(objective.groups):
        extra = ledger.remaining_search
        meter.measure(best_trial.uid, best_trial.circuit, "dqas-refine", total=extra)
    # The final reserve is spent only after the leader is frozen.
    frozen_loss, final_se = meter.assess(best_trial, "final")
    return dict(
        method="dqas",
        seed=int(cfg["seed"]),
        layers=layers,
        pool=[list(gate) for gate in pool],
        candidate=asdict(best_trial),
        best_choice=list(best_choice),
        policy=policy.snapshot(),
        loss=float(frozen_loss),
        se=float(final_se),
        best_search_loss=float(best_loss),
        spent=ledger.spent,
        final=ledger.spent_final,
        trace=trace,
        history=history,
        log=meter.log,
        seconds=perf_counter() - start,
    )
