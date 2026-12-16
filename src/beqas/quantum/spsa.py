from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from beqas.circuits import Candidate

from .evaluator import Evaluator


@dataclass(frozen=True, slots=True)
class SPSAStep:
    step: int
    a_k: float
    c_k: float
    energy_plus: float
    energy_minus: float
    gradient_norm: float
    shots: int


def optimize_spsa(
    candidate: Candidate,
    evaluator: Evaluator,
    rng: np.random.Generator,
    *,
    steps: int,
    shots_per_group: int,
    a: float = 0.15,
    c: float = 0.1,
    alpha: float = 0.602,
    gamma: float = 0.101,
) -> tuple[Candidate, list[SPSAStep]]:
    if candidate.genome.parameter_count == 0 or steps <= 0:
        return candidate, []
    allocation = {group.group_id: shots_per_group for group in evaluator.groups}
    full_step_cost = 2 * sum(allocation.values())
    theta = np.asarray(candidate.theta, dtype=float)
    records: list[SPSAStep] = []
    for local_step in range(steps):
        if not evaluator.ledger.can_reserve(full_step_cost, "search"):
            break
        global_step = candidate.optimization_steps + local_step + 1
        a_k = a / ((global_step + 10) ** alpha)
        c_k = c / (global_step**gamma)
        delta = rng.choice(np.array([-1.0, 1.0]), size=theta.size)
        plus = candidate.with_theta(theta + c_k * delta, stage="spsa-plus")
        minus = candidate.with_theta(theta - c_k * delta, stage="spsa-minus")
        plus_estimate = evaluator.evaluate(
            plus,
            allocation,
            purpose=f"spsa:{candidate.candidate_id}:step{global_step}:plus",
            rng=rng,
            use_cache=False,
        )
        minus_estimate = evaluator.evaluate(
            minus,
            allocation,
            purpose=f"spsa:{candidate.candidate_id}:step{global_step}:minus",
            rng=rng,
            use_cache=False,
        )
        gradient = (plus_estimate.energy - minus_estimate.energy) / (2.0 * c_k) * delta
        theta = theta - a_k * gradient
        theta = (theta + math.pi) % (2 * math.pi) - math.pi
        records.append(
            SPSAStep(
                step=global_step,
                a_k=a_k,
                c_k=c_k,
                energy_plus=plus_estimate.energy,
                energy_minus=minus_estimate.energy,
                gradient_norm=float(np.linalg.norm(gradient)),
                shots=full_step_cost,
            )
        )
    optimized = candidate.with_theta(theta, stage="optimized")
    optimized = replace(optimized, optimization_steps=candidate.optimization_steps + len(records))
    return optimized, records

