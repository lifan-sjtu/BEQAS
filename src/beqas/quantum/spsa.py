from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from beqas.circuits import Candidate

from .evaluator import Evaluator


def spsa_learning_rates(
    step: int,
    *,
    a: float = 0.15,
    c: float = 0.1,
    alpha: float = 0.602,
    gamma: float = 0.101,
    offset: int = 10,
) -> tuple[float, float]:
    """Return the SPSA gain pair for one global step.

    ``offset`` keeps the gain finite for one-based steps.  The standalone
    solver uses zero offset with a smaller gain so a short SPSA budget moves
    parameters without jumping across the Bloch sphere.
    """
    if step < 1:
        raise ValueError("SPSA step must be positive")
    return a / ((step + offset) ** alpha), c / (step ** gamma)


def spsa_update(
    theta,
    difference: float,
    delta,
    *,
    a_k: float,
    c_k: float,
    maximize: bool = False,
    wrap: bool = True,
):
    """Apply one simultaneous-perturbation estimate to a parameter vector."""
    gradient = difference / (2.0 * c_k) * delta
    updated = theta + (a_k if maximize else -a_k) * gradient
    if wrap:
        updated = (updated + math.pi) % (2 * math.pi) - math.pi
    return updated, gradient


@dataclass(frozen=True, slots=True)
class SPSAStep:
    step: int
    a_k: float
    c_k: float
    energy_plus: float
    energy_minus: float
    gradient_norm: float
    shots: int
    # The norm is a noisy estimate.  Keep the uncertainty of the finite-shot
    # difference alongside it so callers do not read the norm as ground truth.
    difference_se: float = 0.0
    gradient_se: float = 0.0
    gradient_snr: float = 0.0
    accepted: bool = True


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
    min_snr: float = 0.0,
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
        a_k, c_k = spsa_learning_rates(
            global_step, a=a, c=c, alpha=alpha, gamma=gamma, offset=10
        )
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
        difference = plus_estimate.energy - minus_estimate.energy
        difference_se = math.hypot(
            plus_estimate.standard_error, minus_estimate.standard_error
        )
        gradient_se = difference_se / (2.0 * c_k)
        if difference_se > 0:
            gradient_snr = abs(difference) / difference_se
        else:
            gradient_snr = math.inf if difference != 0 else 0.0
        accepted = gradient_snr >= min_snr
        if evaluator.event_sink:
            evaluator.event_sink(dict(type="spsa_signal", candidate_id=candidate.candidate_id,
                                      step=global_step, difference=difference, c=c_k,
                                      se=difference_se, gradient_se=gradient_se,
                                      gradient_snr=gradient_snr, accepted=accepted,
                                      spent=evaluator.ledger.spent))
        if accepted:
            theta, gradient = spsa_update(
                theta, difference, delta, a_k=a_k, c_k=c_k, maximize=False
            )
        else:
            gradient = difference / (2.0 * c_k) * delta
        records.append(
            SPSAStep(
                step=global_step,
                a_k=a_k,
                c_k=c_k,
                energy_plus=plus_estimate.energy,
                energy_minus=minus_estimate.energy,
                gradient_norm=float(np.linalg.norm(gradient)),
                shots=full_step_cost,
                difference_se=difference_se,
                gradient_se=gradient_se,
                gradient_snr=gradient_snr,
                accepted=accepted,
            )
        )
        if not accepted:
            # A noisy simultaneous-perturbation difference is not a usable
            # gradient.  Stopping prevents the update direction from becoming
            # a random walk; a caller can resume with more shots later.
            break
    optimized = candidate.with_theta(theta, stage="optimized")
    optimized = replace(optimized, optimization_steps=candidate.optimization_steps + len(records))
    return optimized, records

