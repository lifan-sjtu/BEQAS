"""Phase-1 self-evolving search loop.

The loop keeps a persistent parameter state, evaluates every candidate with
the shared shot ledger, trains parent and child equally before comparing
them, and optionally trains a PyTorch policy over dynamically masked actions.
All online evaluation goes through ``Meter``; exact diagnostics are only used
after the final circuit has been frozen.
"""
from __future__ import annotations

from types import SimpleNamespace
from time import perf_counter

import numpy as np

from beqas.circuits.operator_pool import as_qasm, count_resources, gate_wires
from beqas.circuits.structure import apply_action, candidate_actions
from beqas.learning.encoders import (
    ACTION_DIM,
    STATE_DIM,
    action_features,
    pauli_axis_strengths,
    state_features,
)
from beqas.learning.reward import structure_reward
from beqas.learning.structure_policy import StructurePolicy
from beqas.optimization import AdaptiveSPSA, ParameterOptimizer, Trial
from beqas.search.meter import Meter


def _has_rotation(gates):
    return any(gate[0] in ("rx", "ry", "rz", "rxx", "ryy", "rzz") for gate in gates)


def _legal_resources(cfg, gates):
    return count_resources(
        gates, int(cfg["n"]), tuple(cfg["gates"]), keep_identity=True
    )


def _stalled(losses, patience: int, min_improvement: float = 0.0) -> bool:
    """Stop after a window with no improvement beyond the noise margin."""
    if int(patience) <= 0 or len(losses) <= int(patience):
        return False
    previous = min(losses[: -int(patience)])
    recent = min(losses[-int(patience) :])
    return recent >= previous - float(min_improvement)


def _summary(trial, cfg):
    depth, two = _legal_resources(cfg, trial.circuit)
    return {
        "uid": int(trial.uid),
        "depth": int(depth),
        "two": int(two),
        "gates": [list(g) for g in trial.circuit],
        "ids": list(trial.ids),
        "steps": int(trial.steps),
        "training": int(trial.training),
    }


def _heuristic_scores(actions, parent, cfg, objective):
    n = int(cfg["n"])
    local_axes, edge_axes, mixed_edges, total = pauli_axis_strengths(objective, n)
    scores = []
    for action in actions:
        q1, q2 = -1, -1
        name = ""
        if action.gate is not None:
            name = str(action.gate[0])
            wires = gate_wires(action.gate)
            q1 = wires[0] if wires else -1
            q2 = wires[1] if len(wires) > 1 else -1
        elif 0 <= action.index < len(parent.circuit):
            name = str(parent.circuit[action.index][0])
            wires = gate_wires(parent.circuit[action.index])
            q1 = wires[0] if wires else -1
            q2 = wires[1] if len(wires) > 1 else -1
        if q2 >= 0:
            a, b = sorted((q1, q2))
            if name == "rxx":
                score = float(edge_axes[a, b, 0])
            elif name == "ryy":
                score = float(edge_axes[a, b, 1])
            elif name == "rzz":
                score = float(edge_axes[a, b, 2])
            elif name in ("cx", "cz", "swap"):
                score = float(np.max(edge_axes[a, b])) + 0.5 * float(mixed_edges[a, b])
            else:
                score = 0.0
            score /= total
        elif q1 >= 0:
            axis = {"rx": 0, "ry": 1, "rz": 2, "x": 0, "y": 1, "z": 2}.get(name)
            score = float(local_axes[q1, axis]) / total if axis is not None else 0.0
        else:
            score = 0.0
        if action.kind in ("delete", "move", "train"):
            score *= 0.25
        if action.kind == "add_entangler" or action.kind == "add_rotation":
            score += 0.01
        scores.append(score)
    return np.asarray(scores, dtype=float)


def run_phase1(
    objective,
    cfg: dict,
    *,
    method: str = "M2",
    initial=None,
    batch: int = 128,
    local_steps: int = 1,
    initial_steps: int = 1,
    max_actions: int = 120,
    max_iterations: int = 100000,
    patience: int = 0,
    min_improvement: float = 0.0,
    min_snr: float = 0.5,
    policy: StructurePolicy | None = None,
    train_policy: bool = True,
    policy_explore: bool = True,
    reward_reference: float = 1000.0,
    lambda_depth: float = 1e-3,
    lambda_two: float = 1e-2,
    verification=None,
) -> dict:
    if method not in ("M0", "M1", "M2", "M3", "M4"):
        raise ValueError("method must be M0, M1, M2, M3 or M4")
    if int(local_steps) < 1 or int(initial_steps) < 0:
        raise ValueError("local_steps must be positive and initial_steps non-negative")
    started = perf_counter()
    starts, _ = objective.space(cfg)
    if initial is None:
        initial = next(
            (start for start in starts if _has_rotation(start)),
            starts[1] if len(starts) > 1 else starts[0],
        )
    initial = tuple(tuple(g) for g in initial)
    n = int(cfg["n"])
    if verification is not None:
        verification.space(cfg)
    meter = Meter(objective, int(cfg["budget"]), int(cfg["seed"]), int(batch), verification)
    ledger = meter.ledger
    eval_shots = max(int(batch), 2 * len(objective.groups))
    adaptive = AdaptiveSPSA(min_snr=float(min_snr))
    fixed_optimizer = ParameterOptimizer("spsa")
    opt_rng = np.random.default_rng([int(cfg["seed"]), 5141])
    action_rng = meter.actions
    policy = policy if policy is not None else (
        StructurePolicy(seed=int(cfg["seed"])) if method == "M4" else None
    )
    if policy is not None and (
        policy.state_dim != STATE_DIM or policy.action_dim != ACTION_DIM
    ):
        raise ValueError("policy feature dimensions do not match phase-1 encoders")

    leader = Trial.create(initial, uid=0)
    uid = 0
    loss, se = meter.assess(leader, "initial", total=eval_shots)
    loss_history = [float(loss)]
    history = []
    architecture_history = []
    policy_history = []
    gradient_history = []
    trace = [[int(ledger.spent), float(-loss)]]
    initial_completed = 0
    donor_pool: list[tuple] = []

    def _remember(circuit):
        """Keep a small archive of past leaders for recombination."""
        snapshot = tuple(tuple(gate) for gate in circuit)
        if snapshot and snapshot not in donor_pool:
            donor_pool.append(snapshot)
        del donor_pool[:-8]

    def _capture_gradients(trial, trainer, iteration, start):
        for record in trial.gradients[start:]:
            gradient_history.append(
                {"trainer": trainer, "iteration": int(iteration), **record}
            )

    # Every trained baseline pays for initial training.  M0 uses the
    # non-adaptive SPSA update as the fixed-Ansatz baseline; M1-M4 use the
    # adaptive persistent schedule.
    for _ in range(int(initial_steps)):
        if not meter.can(2 * int(batch)):
            break
        start = len(leader.gradients)
        if method == "M0":
            ok = fixed_optimizer.step(leader, meter, opt_rng, stage="initial")
        else:
            ok = adaptive.step(leader, meter, opt_rng, stage="initial") is not None
        if not ok:
            break
        _capture_gradients(leader, "initial", initial_completed, start)
        initial_completed += 1
        if meter.can(eval_shots):
            loss, se = meter.assess(leader, "post_initial", total=eval_shots)
            trace.append([int(ledger.spent), float(-loss)])
            loss_history.append(float(loss))

    _remember(leader.circuit)

    # M0/M1: continue parameters only; no structural edits.
    if method in ("M0", "M1"):
        for _ in range(int(max_iterations)):
            if not meter.can(2 * int(batch)):
                break
            start = len(leader.gradients)
            if method == "M0":
                ok = fixed_optimizer.step(leader, meter, opt_rng, stage="train")
            else:
                ok = adaptive.step(leader, meter, opt_rng, stage="train") is not None
            if not ok:
                break
            architecture_history.append(_summary(leader, cfg))
            _capture_gradients(
                leader,
                "fixed_spsa" if method == "M0" else "adaptive_spsa",
                len(architecture_history),
                start,
            )
            if meter.can(eval_shots):
                loss, se = meter.assess(leader, "train_eval", total=eval_shots)
                trace.append([int(ledger.spent), float(-loss)])
                loss_history.append(float(loss))
                if _stalled(loss_history, patience, min_improvement):
                    break
            else:
                break
    elif method in ("M2", "M3", "M4"):
        for _ in range(int(max_iterations)):
            # A structural iteration needs two equal training passes, two
            # independent evaluations, and enough budget left for both.
            minimum = 2 * eval_shots + (4 * int(batch) * int(local_steps) if method != "M0" else 0)
            if not meter.can(minimum):
                break
            actions = candidate_actions(
                leader,
                cfg,
                action_rng,
                max_actions=max_actions,
                donors=donor_pool,
            )
            if not actions:
                break
            before = int(ledger.spent)
            action_index = None
            action = None
            state_vec = None
            action_matrix = None
            policy_probs = None
            if method == "M4":
                state_vec = state_features(
                    leader,
                    cfg,
                    objective=objective,
                    loss=loss,
                    se=se,
                    remaining=ledger.remaining_search,
                )
                action_matrix = np.stack(
                    [action_features(a, leader, cfg, objective=objective) for a in actions]
                )
                action_index, policy_probs = policy.choose(
                    state_vec,
                    action_matrix,
                    explore=policy_explore,
                    rng=action_rng,
                )
                action = actions[int(action_index)]
            elif method == "M3":
                scores = _heuristic_scores(actions, leader, cfg, objective)
                scale = max(1e-9, float(np.max(np.abs(scores))))
                temperature = 0.08 + 0.05 * scale
                logits = (scores - float(np.max(scores))) / max(temperature, 1e-9)
                probs = np.exp(np.clip(logits, -40, 0))
                probs = probs / probs.sum()
                action_index = int(action_rng.choice(len(actions), p=probs))
                action = actions[action_index]
            else:
                action_index = int(action_rng.integers(len(actions)))
                action = actions[action_index]

            if action.kind == "train":
                start = len(leader.gradients)
                record = adaptive.step(leader, meter, opt_rng, stage="train")
                _capture_gradients(leader, "train_action", len(history) + 1, start)
                if record is not None and meter.can(eval_shots):
                    loss, se = meter.assess(leader, "train_eval", total=eval_shots)
                    trace.append([int(ledger.spent), float(-loss)])
                    loss_history.append(float(loss))
                if policy is not None:
                    policy.discard()
                history.append(
                    {
                        "iteration": len(history) + 1,
                        "action": "train",
                        "reward": 0.0,
                        "parent_loss": float(loss),
                        "parent_se": float(se),
                        "chosen": "parent",
                        "spent": int(ledger.spent),
                        "delta_shots": int(ledger.spent) - before,
                    }
                )
                architecture_history.append(_summary(leader, cfg))
                if _stalled(loss_history, patience, min_improvement):
                    break
                continue

            uid += 1
            try:
                child = apply_action(leader, action, uid)
            except ValueError:
                if policy is not None:
                    policy.discard()
                continue
            parent_depth, parent_two = _legal_resources(cfg, leader.circuit)
            child_depth, child_two = _legal_resources(cfg, child.circuit)
            parent_has_params = bool(leader.params)
            child_has_params = bool(child.params)
            if parent_has_params and child_has_params:
                planned_parent = planned_child = int(local_steps)
            elif (not parent_has_params) and child_has_params:
                # A parameter-free parent cannot receive training; let the
                # parameterized child take the planned steps.
                planned_parent, planned_child = 0, int(local_steps)
            else:
                planned_parent = planned_child = 0
            child_completed = 0
            parent_completed = 0
            for _ in range(planned_parent):
                if not meter.can(2 * int(batch)):
                    break
                start = len(leader.gradients)
                parent_record = adaptive.step(leader, meter, opt_rng, stage="compare_parent")
                if parent_record is None:
                    break
                _capture_gradients(
                    leader, "compare_parent", len(history) + 1, start
                )
                parent_completed += 1
            for _ in range(planned_child):
                if not meter.can(2 * int(batch)):
                    break
                start = len(child.gradients)
                child_record = adaptive.step(child, meter, opt_rng, stage="compare_child")
                if child_record is None:
                    break
                _capture_gradients(
                    child, "compare_child", len(history) + 1, start
                )
                child_completed += 1
            if (
                parent_completed != planned_parent
                or child_completed != planned_child
            ):
                # Never compare a child that received more local training than
                # its parent.  The parent is kept (possibly partially trained).
                if policy is not None:
                    policy.discard()
                history.append(
                    {
                        "iteration": len(history) + 1,
                        "action": str(action.kind),
                        "reward": 0.0,
                        "chosen": "parent",
                        "parent_trained": int(parent_completed),
                        "child_trained": int(child_completed),
                        "spent": int(ledger.spent),
                        "delta_shots": int(ledger.spent) - before,
                        "incomplete_comparison": True,
                    }
                )
                continue
            if not meter.can(2 * eval_shots):
                if policy is not None:
                    policy.discard()
                break
            parent_loss, parent_se = meter.assess(
                leader, "compare_parent_eval", total=eval_shots
            )
            child_loss, child_se = meter.assess(
                child, "compare_child_eval", total=eval_shots
            )
            shots_used = int(ledger.spent) - before
            reward_info = structure_reward(
                parent_loss,
                child_loss,
                shots_used,
                parent_se=parent_se,
                child_se=child_se,
                parent_depth=parent_depth,
                child_depth=child_depth,
                parent_two=parent_two,
                child_two=child_two,
                reference_shots=reward_reference,
                lambda_depth=lambda_depth,
                lambda_two=lambda_two,
            )
            # Confidence-aware leader selection: prefer reliably lower loss,
            # then smaller depth/two-qubit cost and fewer gates.
            parent_rank = (parent_loss + 0.5 * parent_se, parent_depth, parent_two, len(leader.circuit))
            child_rank = (child_loss + 0.5 * child_se, child_depth, child_two, len(child.circuit))
            chosen_child = child_rank < parent_rank
            policy_update = None
            if policy is not None:
                if train_policy:
                    policy_update = policy.update(reward_info["reward"])
                else:
                    policy.discard()
            if chosen_child:
                leader = child
                loss, se = child_loss, child_se
            else:
                loss, se = parent_loss, parent_se
            trace.append([int(ledger.spent), float(-loss)])
            loss_history.append(float(loss))
            history.append(
                {
                    "iteration": len(history) + 1,
                    "action": str(action.kind),
                    "action_index": action_index,
                    "donor": action.donor,
                    "segment_length": len(action.segment),
                    "reward": reward_info,
                    "parent_loss": float(parent_loss),
                    "parent_se": float(parent_se),
                    "child_loss": float(child_loss),
                    "child_se": float(child_se),
                    "parent_depth": int(parent_depth),
                    "child_depth": int(child_depth),
                    "parent_two": int(parent_two),
                    "child_two": int(child_two),
                    "chosen": "child" if chosen_child else "parent",
                    "parent_trained": int(parent_completed),
                    "child_trained": int(child_completed),
                    "spent": int(ledger.spent),
                    "delta_shots": shots_used,
                }
            )
            architecture_history.append(_summary(leader, cfg))
            _remember(leader.circuit)
            if policy_update is not None:
                policy_history.append(
                    {
                        "iteration": len(history),
                        "action": str(action.kind),
                        "chosen_index": int(action_index),
                        "probability": float(policy_probs[action_index]) if policy_probs is not None else None,
                        **policy_update,
                    }
                )
            if _stalled(loss_history, patience, min_improvement):
                break
    final_loss, final_se = meter.measure(leader.uid, leader.circuit, "final")
    final_counts = {key: dict(value) for key, value in meter.last_counts.items()}
    final_view = SimpleNamespace(
        circuit=tuple(leader.circuit),
        counts=final_counts,
        score=-float(final_loss),
        radius=float(final_se),
    )
    diagnostics = objective.diagnostics(final_view)
    depth, two = _legal_resources(cfg, leader.circuit)
    lowered_depth, lowered_two = count_resources(
        leader.circuit, n, tuple(cfg["gates"])
    )
    return {
        "method": method,
        "n": n,
        "budget": int(cfg["budget"]),
        "seed": int(cfg["seed"]),
        "batch": int(batch),
        "spent": int(ledger.spent),
        "spent_search": int(ledger.spent_search),
        "final": int(ledger.spent_final),
        "search_loss": float(loss),
        "loss": float(final_loss),
        "se": float(final_se),
        "final_se": float(final_se),
        "value": float(-final_loss * objective.sign),
        "depth": int(depth),
        "two": int(two),
        "lowered_depth": int(lowered_depth),
        "lowered_two": int(lowered_two),
        "gates": [list(g) for g in leader.circuit],
        "ids": list(leader.ids),
        "parameters": dict(leader.params),
        "steps": int(leader.steps),
        "initial_steps": int(initial_completed),
        "diagnostics": diagnostics,
        "qasm": as_qasm(leader.circuit, n),
        "trace": trace,
        "history": history,
        "architecture_history": architecture_history,
        "gradient_history": gradient_history,
        "policy_history": policy_history,
        "policy_snapshot": policy.snapshot() if policy is not None else None,
        "meter_log": list(meter.log),
        "final_counts": final_counts,
        "engine": "Phase1",
        "seconds": perf_counter() - started,
    }
