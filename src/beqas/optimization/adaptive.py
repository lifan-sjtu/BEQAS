"""Persistent SPSA training for the phase-1 structure search loop.

Unlike the legacy single-shot ``ParameterOptimizer.spsa`` path this class
keeps a tiny per-gate signal state on the :class:`Trial`, uses the separate
SPSA gain schedule of the standalone solver, records the finite-shot gradient
uncertainty, and can pause/retry a noisy perturbation instead of treating a
noisy gradient norm as ground truth.
"""
from __future__ import annotations

import math
import numpy as np

from beqas.quantum import spsa_learning_rates, spsa_update


class AdaptiveSPSA:
    def __init__(
        self,
        *,
        a: float = 0.09,
        c: float = 0.18,
        alpha: float = 0.602,
        gamma: float = 0.101,
        offset: int = 0,
        min_snr: float = 0.0,
        max_shots: int = 8192,
        max_retries: int = 1,
    ):
        if a <= 0 or c <= 0 or max_shots < 2 or max_retries < 0:
            raise ValueError("invalid adaptive SPSA parameters")
        if min_snr < 0:
            raise ValueError("min_snr must be non-negative")
        self.a = float(a)
        self.c = float(c)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.offset = int(offset)
        self.min_snr = float(min_snr)
        self.max_shots = int(max_shots)
        self.max_retries = int(max_retries)

    @staticmethod
    def _floor(meter) -> int:
        return max(2 * len(meter.obj.groups), 2)

    def _shots_for(self, trial, keys, meter, state):
        floor = self._floor(meter)
        base = max(floor, int(meter.batch))
        shots = max(floor, int(state.get("shots", base)))
        shots = min(self.max_shots, shots)
        remaining = meter.ledger.remaining_search
        if remaining < 2 * shots:
            shots = remaining // 2
        if shots < floor:
            return None
        return int(shots)

    def step(
        self,
        trial,
        meter,
        rng,
        active=None,
        stage: str = "train",
        *,
        min_snr: float | None = None,
    ) -> dict | None:
        keys = list(trial.params if active is None else active)
        if not keys or meter.kind == "final":
            return None
        threshold = self.min_snr if min_snr is None else float(min_snr)
        state = {}
        for key in keys:
            item = dict(
                trial.spsa_state.get(
                    key, dict(shots=int(meter.batch), snr=0.0, accepted=0, rejected=0)
                )
            )
            state[key] = item
        shots = self._shots_for(trial, keys, meter, next(iter(state.values())))
        if shots is None:
            return None
        theta = np.array([trial.params[key] for key in keys], dtype=float)
        step = trial.steps + 1
        a_k, c_k = spsa_learning_rates(
            step, a=self.a, c=self.c, alpha=self.alpha, gamma=self.gamma, offset=self.offset
        )
        delta = rng.choice(np.array([-1.0, 1.0]), size=len(keys))
        total_cost = 0
        attempts = 0
        record = None
        accepted = False
        final_attempt_shots = shots
        while attempts <= self.max_retries:
            floor = self._floor(meter)
            if not meter.can(2 * shots):
                shots = meter.ledger.remaining_search // 2
            if shots < floor or not meter.can(2 * shots):
                break
            plus = trial.bind(dict(zip(keys, map(float, theta + c_k * delta))))
            minus = trial.bind(dict(zip(keys, map(float, theta - c_k * delta))))
            loss_plus, se_plus = meter.measure(
                trial.uid, plus, f"{stage}:spsa+", total=shots
            )
            loss_minus, se_minus = meter.measure(
                trial.uid, minus, f"{stage}:spsa-", total=shots
            )
            cost = 2 * shots
            total_cost += cost
            attempts += 1
            final_attempt_shots = shots
            difference = loss_plus - loss_minus
            difference_se = math.hypot(se_plus, se_minus)
            gradient_se = difference_se / max(2.0 * c_k, 1e-12)
            snr = abs(difference) / max(difference_se, 1e-12)
            accepted = threshold <= 0.0 or snr >= threshold
            record = dict(
                stage=stage,
                step=step,
                a_k=a_k,
                c_k=c_k,
                shots_by_evaluation=shots,
                shots=cost,
                loss_plus=float(loss_plus),
                loss_minus=float(loss_minus),
                difference=float(difference),
                difference_se=float(difference_se),
                gradient_norm=abs(difference) / max(2.0 * c_k, 1e-12),
                gradient_se=float(gradient_se),
                gradient_snr=float(snr),
                accepted=bool(accepted),
                attempts=attempts,
            )
            if accepted or attempts > self.max_retries:
                break
            # Spend more shots on the same noisy direction before pausing.
            next_shots = min(self.max_shots, max(shots * 2, floor))
            if not meter.can(2 * next_shots):
                break
            shots = next_shots

        if record is None:
            return None
        gradient = None
        if accepted:
            new_theta, gradient = spsa_update(
                theta,
                record["difference"],
                delta,
                a_k=a_k,
                c_k=c_k,
            )
            trial.circuit = trial.bind(dict(zip(keys, map(float, new_theta))))
            record["gradient"] = dict(zip(keys, map(float, gradient)))
        else:
            record["gradient"] = {}
        trial.training += total_cost
        trial.steps = step
        trial.gradients.append(record)
        next_shots = min(
            self.max_shots,
            max(self._floor(meter), int(final_attempt_shots if accepted else final_attempt_shots * 2)),
        )
        for key in keys:
            item = state[key]
            item["shots"] = next_shots
            item["snr"] = float(record["gradient_snr"])
            item["accepted"] = int(item.get("accepted", 0)) + int(accepted)
            item["rejected"] = int(item.get("rejected", 0)) + int(not accepted)
            trial.spsa_state[key] = item
        return record
