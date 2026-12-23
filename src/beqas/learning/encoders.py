"""Lightweight task, circuit and action encoders for phase-1 policies.

These encoders intentionally use summary statistics rather than per-qubit
parameters, so one policy can accept circuits and problems of different sizes.
They read only the task specification and sampled losses, never the exact
state vector.
"""
from __future__ import annotations

import math
import numpy as np

from beqas.circuits.operator_pool import (
    TWO_QUBIT,
    TWO_ROTATIONS,
    gate_wires,
    legal_circuit,
    module_pool,
)

KINDS = (
    "train",
    "add_rotation",
    "add_entangler",
    "delete",
    "replace",
    "move",
    "rewire",
    "recombine",
)
GATE_NAMES = (
    "h", "x", "y", "z", "s", "t", "rx", "ry", "rz",
    "cx", "cz", "swap", "rxx", "ryy", "rzz",
)
TASK_DIM = 24
CIRCUIT_DIM = 14
STATE_DIM = TASK_DIM + CIRCUIT_DIM
ACTION_DIM = len(KINDS) + len(GATE_NAMES) + 17


def interaction_strengths(objective, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Summarize local and pairwise Hamiltonian coupling strength.

    Returns ``(local, edges, total)`` where ``edges[a,b]`` (a < b) is the sum
    of absolute coefficients of all two-qubit Pauli terms on that pair.  For
    non-Hamiltonian objectives the arrays are zero and ``total`` is one.
    """
    local = np.zeros(n, dtype=float)
    edges = np.zeros((n, n), dtype=float)
    total = 0.0
    ham = getattr(objective, "hamiltonian", None)
    if ham is None:
        return local, edges, 1.0
    for term in getattr(ham, "terms", ()):
        coefficient = abs(float(getattr(term, "coefficient", 0.0)))
        pauli = str(getattr(term, "pauli", ""))
        wires = [i for i, char in enumerate(pauli) if char != "I"]
        total += coefficient
        if len(wires) == 1:
            local[wires[0]] += coefficient
        elif len(wires) == 2:
            a, b = sorted(wires)
            edges[a, b] += coefficient
        elif wires:
            # Higher-order terms are kept in the state summary, not assigned
            # to a particular edge.  Their magnitude still affects scaling.
            for q in wires:
                local[q] += coefficient / len(wires)
    return local, edges, max(1.0, total)


def pauli_axis_strengths(objective, n: int):
    """Return local and edge strengths split by Pauli axis.

    ``local[q, a]`` and ``edges[a, b, a]`` cover X/Y/Z (axis index 0/1/2) for
    single- and two-qubit same-axis terms.  Mixed two-qubit terms (for example
    ``XY``) are retained in ``mixed[a, b]``; higher-order terms still affect
    ``total`` and the task-feature counts instead of being silently dropped.
    """
    local = np.zeros((n, 3), dtype=float)
    edges = np.zeros((n, n, 3), dtype=float)
    mixed = np.zeros((n, n), dtype=float)
    total = 0.0
    ham = getattr(objective, "hamiltonian", None)
    if ham is None:
        return local, edges, mixed, 1.0
    for term in getattr(ham, "terms", ()):
        coefficient = abs(float(getattr(term, "coefficient", 0.0)))
        pauli = str(getattr(term, "pauli", ""))
        wires = [i for i, char in enumerate(pauli) if char != "I"]
        total += coefficient
        if len(wires) == 1:
            q = wires[0]
            char = pauli[q]
            if char in "XYZ":
                local[q, "XYZ".index(char)] += coefficient
        elif len(wires) == 2:
            ordered = sorted((q, pauli[q]) for q in wires)
            a, b = ordered[0][0], ordered[1][0]
            c1, c2 = ordered[0][1], ordered[1][1]
            if c1 == c2 and c1 in "XYZ":
                edges[a, b, "XYZ".index(c1)] += coefficient
            else:
                mixed[a, b] += coefficient
    return local, edges, mixed, max(1.0, total)


def _task_scale(objective) -> float:
    ham = getattr(objective, "hamiltonian", None)
    if ham is None:
        return 1.0
    total = abs(float(getattr(objective, "raw_offset", 0.0)))
    for term in getattr(ham, "terms", ()):
        total += abs(float(getattr(term, "coefficient", 0.0)))
    return max(1.0, total)


def _kind_onehot(objective, n: int) -> np.ndarray:
    out = np.zeros(4, dtype=float)
    mapping = {"diagonal_ising": 0, "hamiltonian": 1, "state": 2, "distribution": 3}
    out[mapping.get(getattr(objective, "kind", ""), 0)] = 1.0
    return out


def task_features(objective, cfg: dict) -> np.ndarray:
    n = int(cfg["n"])
    edges = {tuple(sorted((int(a), int(b)))) for a, b in cfg["edges"] if a != b}
    density = len(edges) / max(1.0, n * (n - 1) / 2)
    initial_weight = str(cfg.get("initial", "0" * n)).count("1") / max(1, n)
    local, pair, total = interaction_strengths(objective, n)
    ham = getattr(objective, "hamiltonian", None)
    terms = tuple(getattr(ham, "terms", ())) if ham is not None else ()
    coeffs = [abs(float(getattr(term, "coefficient", 0.0))) for term in terms]
    mean_abs = float(np.mean(coeffs)) if coeffs else 0.0
    max_abs = float(np.max(coeffs)) if coeffs else 0.0
    local_n = pair_n = high_n = 0
    for term in terms:
        support = sum(1 for ch in str(getattr(term, "pauli", "")) if ch != "I")
        if support == 1:
            local_n += 1
        elif support == 2:
            pair_n += 1
        elif support > 2:
            high_n += 1
    count = max(1, len(terms))
    peak = 0.0
    entropy = 0.0
    target = getattr(objective, "target", None)
    if target is not None:
        if getattr(objective, "kind", "") == "state":
            probs = np.abs(np.asarray(target, dtype=complex)) ** 2
        else:
            probs = np.asarray(target, dtype=float)
        probs = np.maximum(0.0, probs)
        if probs.sum() > 0:
            probs = probs / probs.sum()
            peak = float(probs.max())
            entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, None))) / (n * math.log(2)))
    local_axes, edge_axes, mixed_edges, axis_total = pauli_axis_strengths(objective, n)
    local_axis_fractions = local_axes.sum(axis=0) / axis_total
    edge_axis_fractions = edge_axes.sum(axis=(0, 1)) / axis_total
    mixed_fraction = float(mixed_edges.sum() / axis_total)
    return np.asarray(
        [
            *_kind_onehot(objective, n),
            n / 8.0,
            float(cfg["budget"]) / 1_000_000.0,
            float(cfg["depth"]) / 64.0,
            float(cfg["limit"]) / 256.0,
            density,
            initial_weight,
            mean_abs,
            max_abs,
            local_n / count,
            pair_n / count,
            high_n / count,
            peak,
            entropy,
            *local_axis_fractions,
            *edge_axis_fractions,
            mixed_fraction,
        ],
        dtype=float,
    )


def circuit_features(
    trial,
    cfg: dict,
    *,
    objective=None,
    loss: float = 0.0,
    se: float = 0.0,
    remaining: int | None = None,
) -> np.ndarray:
    n = int(cfg["n"])
    gates = list(getattr(trial, "circuit", ()))
    depth, two = 0, 0
    try:
        from beqas.circuits.operator_pool import count_resources
        depth, two = count_resources(
            gates, n, tuple(cfg["gates"]), keep_identity=True
        )
    except Exception:
        pass
    params = list(getattr(trial, "params", ()))
    angles = [abs(float(p)) for p in params]
    rotations = sum(1 for gate in gates if gate[0] in ("rx", "ry", "rz"))
    modules = sum(1 for gate in gates if gate[0] in ("rxx", "ryy", "rzz"))
    pairs = {
        tuple(sorted(gate_wires(gate)))
        for gate in gates
        if len(gate_wires(gate)) == 2
    }
    graph_edges = {tuple(sorted((int(a), int(b)))) for a, b in cfg["edges"] if a != b}
    coverage = len(pairs & graph_edges) / max(1, len(graph_edges))
    remaining_frac = 0.0
    if remaining is not None and int(cfg["budget"]) > 0:
        remaining_frac = max(0.0, min(1.0, remaining / float(cfg["budget"])))
    scale = _task_scale(objective) if objective is not None else 1.0
    return np.asarray(
        [
            depth / max(1.0, float(cfg["depth"])),
            two / max(1.0, float(cfg["limit"])),
            len(gates) / max(1.0, 2.0 * n),
            len(params) / max(1.0, len(gates)),
            (float(np.mean(angles)) / math.pi) if angles else 0.0,
            coverage,
            rotations / max(1.0, len(gates)),
            modules / max(1.0, len(gates)),
            math.tanh(float(loss) / max(1.0, scale)),
            math.tanh(float(se) / max(1.0, scale)),
            min(1.0, int(getattr(trial, "steps", 0)) / 100.0),
            remaining_frac,
            sum(1 for gate in gates if gate[0] in TWO_QUBIT) / max(1.0, len(gates)),
            len({q for gate in gates for q in gate_wires(gate)}) / max(1.0, n),
        ],
        dtype=float,
    )


def state_features(trial, cfg: dict, *, objective=None, loss=0.0, se=0.0, remaining=None) -> np.ndarray:
    return np.concatenate(
        [
            task_features(objective, cfg)
            if objective is not None
            else np.zeros(TASK_DIM, dtype=float),
            circuit_features(
                trial, cfg, objective=objective, loss=loss, se=se, remaining=remaining
            ),
        ]
    )


def _gate_name(action, parent) -> str:
    if action.gate is not None:
        return str(action.gate[0])
    if action.kind == "train":
        return ""
    if 0 <= action.index < len(parent.circuit):
        return str(parent.circuit[action.index][0])
    return ""


def _wire_pair(action, parent) -> tuple[int, int]:
    gate = action.gate
    if gate is None and 0 <= action.index < len(parent.circuit):
        gate = parent.circuit[action.index]
    if gate is None:
        return -1, -1
    wires = gate_wires(gate)
    return (wires[0], wires[1] if len(wires) > 1 else -1)


def action_features(action, parent, cfg: dict, *, objective=None) -> np.ndarray:
    n = int(cfg["n"])
    kind = np.zeros(len(KINDS), dtype=float)
    if action.kind in KINDS:
        kind[KINDS.index(action.kind)] = 1.0
    name = _gate_name(action, parent)
    gate = np.zeros(len(GATE_NAMES), dtype=float)
    if name in GATE_NAMES:
        gate[GATE_NAMES.index(name)] = 1.0
    q1, q2 = _wire_pair(action, parent)
    positions = len(parent.circuit)
    position = action.position if action.position >= 0 else action.index
    pos_norm = position / max(1, positions)
    is_two = name in TWO_QUBIT or name in TWO_ROTATIONS
    delta_depth = 0.0
    delta_two = 0.0
    delta_params = 0.0
    if action.kind == "add_rotation":
        delta_depth = 1.0
        delta_params = 1.0
    elif action.kind == "add_entangler":
        delta_depth = 2.0
        delta_two = 1.0
        delta_params = 1.0 if name in TWO_ROTATIONS else 0.0
    elif action.kind == "delete":
        delta_depth = -1.0 if not is_two else -2.0
        delta_two = -1.0 if is_two else 0.0
        delta_params = -1.0 if name in ("rx", "ry", "rz", "rxx", "ryy", "rzz") else 0.0
    angle = None
    if action.gate is not None:
        if len(action.gate) == 4:
            angle = action.gate[3]
        elif action.gate[0] in ("rx", "ry", "rz"):
            angle = action.gate[2]
    angle_zero = 1.0 if angle is not None and abs(float(angle)) < 1e-12 else 0.0
    allowed = set(str(g) for g in cfg["gates"])
    native = 1.0 if name in allowed else 0.0
    local, edges, total = interaction_strengths(objective, n) if objective is not None else (
        np.zeros(n), np.zeros((n, n)), 1.0
    )
    local_axes, edge_axes, mixed_edges, axis_total = (
        pauli_axis_strengths(objective, n)
        if objective is not None
        else (np.zeros((n, 3)), np.zeros((n, n, 3)), np.zeros((n, n)), 1.0)
    )
    coupling = 0.0
    local_strength = 0.0
    local_axis = np.zeros(3, dtype=float)
    edge_axis = np.zeros(3, dtype=float)
    mixed_edge = 0.0
    if q1 >= 0:
        local_strength = float(local[q1]) / total
        local_axis = local_axes[q1] / axis_total
    if q1 >= 0 and q2 >= 0:
        a, b = sorted((q1, q2))
        coupling = float(edges[a, b]) / total
        edge_axis = edge_axes[a, b] / axis_total
        mixed_edge = float(mixed_edges[a, b] / axis_total)
    return np.asarray(
        [
            *kind,
            *gate,
            q1 / max(1, n),
            (q2 if q2 >= 0 else 0) / max(1, n),
            pos_norm,
            delta_depth / 4.0,
            delta_two / 2.0,
            delta_params / 2.0,
            angle_zero,
            native,
            coupling,
            local_strength,
            *local_axis,
            *edge_axis,
            mixed_edge,
        ],
        dtype=float,
    )
