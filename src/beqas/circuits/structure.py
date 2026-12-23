"""Legal structural actions for the phase-1 self-evolving search loop.

Every edit is expressed through stable gate IDs: retained gates keep both their
ID and optimizer state via :meth:`Trial.child`, deleted gates lose their state,
and newly inserted or replaced gates start at angle ``0.0`` (identity).  The
action table is deliberately independent from any learned policy so a policy
can be evaluated against random or heuristic action selection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from beqas.optimization import Trial

from .operator_pool import (
    SINGLE_GATES,
    TWO_QUBIT,
    TWO_ROTATIONS,
    gate_wires,
    legal_circuit,
    module_pool,
)


@dataclass(frozen=True)
class StructureAction:
    kind: str
    index: int = -1
    gate: tuple | None = None
    position: int = -1
    donor: int | None = None
    segment: tuple = ()


def _validate_index(index: int, size: int, *, allow_end: bool = False) -> None:
    upper = size if allow_end else size - 1
    if not 0 <= int(index) <= upper:
        raise ValueError(f"index {index} outside [0, {upper}]")


def apply_action(parent: Trial, action: StructureAction, uid: int) -> Trial:
    """Apply one structural action and return a child with mapped state."""
    gates = list(parent.circuit)
    size = len(gates)
    if action.kind == "train":
        if not parent.params:
            raise ValueError("train is not legal without parameters")
        return parent.child(uid, list(range(size)))
    if action.kind == "delete":
        _validate_index(action.index, size)
        return parent.child(uid, [i for i in range(size) if i != action.index])
    if action.kind in ("replace", "rewire"):
        _validate_index(action.index, size)
        if action.gate is None:
            raise ValueError("replacement requires a gate")
        edits = list(range(size))
        edits[action.index] = tuple(action.gate)
        return parent.child(uid, edits)
    if action.kind == "move":
        _validate_index(action.index, size)
        _validate_index(action.position, size)
        order = list(range(size))
        gate_index = order.pop(action.index)
        order.insert(action.position, gate_index)
        return parent.child(uid, order)
    if action.kind in ("add_rotation", "add_entangler"):
        _validate_index(action.position, size, allow_end=True)
        if action.gate is None:
            raise ValueError("insertion requires a gate")
        edits = []
        for i in range(size + 1):
            if i == action.position:
                edits.append(tuple(action.gate))
            if i < size:
                edits.append(i)
        return parent.child(uid, edits)
    if action.kind == "recombine":
        _validate_index(action.position, size, allow_end=True)
        if not action.segment:
            raise ValueError("recombination requires a donor segment")
        edits = []
        for i in range(size + 1):
            if i == action.position:
                edits.extend(tuple(gate) for gate in action.segment)
            if i < size:
                edits.append(i)
        return parent.child(uid, edits)
    raise ValueError(f"unknown structure action: {action.kind}")


def combine(parent: Trial, donor: Trial, uid: int, rng, cfg) -> Trial:
    """Graft a contiguous donor segment into the parent (recombination).

    Donor gates are re-inserted as new gates, so their optimizer state is not
    silently inherited.  The returned child is always legal or an exception is
    raised; callers can catch and keep the parent to implement fallback.
    """
    if not donor.circuit:
        return parent.child(uid, list(range(len(parent.circuit))))
    take = int(rng.integers(1, len(donor.circuit) + 1))
    start = int(rng.integers(0, len(donor.circuit) - take + 1))
    segment = list(donor.circuit[start : start + take])
    position = int(rng.integers(0, len(parent.circuit) + 1))
    edits = []
    for i in range(len(parent.circuit) + 1):
        if i == position:
            edits.extend(tuple(g) for g in segment)
        if i < len(parent.circuit):
            edits.append(i)
    child = parent.child(uid, edits)
    if not legal_circuit(child.circuit, cfg):
        raise ValueError("recombined child is illegal")
    return child


def _positions(rng, size: int, count: int = 2) -> list[int]:
    values = {0, size}
    if size:
        values.update(int(rng.integers(0, size + 1)) for _ in range(count))
    return sorted(values)


def _replacements(gate, allowed, rotations, entanglers) -> list[tuple]:
    name = gate[0]
    out = []
    if name in TWO_QUBIT:
        for alt in entanglers:
            if alt == name:
                continue
            if alt in TWO_ROTATIONS:
                out.append((alt, int(gate[1]), int(gate[2]), 0.0))
            else:
                out.append((alt, int(gate[1]), int(gate[2])))
    else:
        names = [n for n in allowed if n in SINGLE_GATES]
        for alt in names:
            if alt == name:
                continue
            if alt in ("rx", "ry", "rz"):
                out.append((alt, int(gate[1]), 0.0))
            else:
                out.append((alt, int(gate[1]), None))
    return out


def candidate_actions(
    parent: Trial,
    cfg: dict,
    rng,
    max_actions: int = 120,
    donors=None,
) -> list[StructureAction]:
    """Enumerate legal actions, then retain a seeded deterministic subset.

    ``donors`` may contain ancestor circuits (or Trial objects).  Each donor
    contributes a sampled contiguous segment as a recombine action; the
    segment is stored in the action so policy scoring and application see the
    exact same edit.
    """
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    modules = module_pool(cfg)
    rotations = modules["rotations"]
    entanglers = modules["entanglers"]
    allowed = [str(g) for g in cfg["gates"]]
    n = int(cfg["n"])
    edges = [tuple(int(x) for x in e) for e in cfg["edges"]]
    actions: list[StructureAction] = []
    if parent.params:
        actions.append(StructureAction("train"))

    # Near-identity growth: every inserted rotation/entangler starts at zero.
    for name in rotations:
        for q in range(n):
            for position in _positions(rng, len(parent.circuit)):
                actions.append(
                    StructureAction("add_rotation", position=position, gate=(name, q, 0.0))
                )
    for name in entanglers:
        for a, b in edges:
            for position in _positions(rng, len(parent.circuit)):
                gate = (
                    (name, a, b, 0.0)
                    if name in TWO_ROTATIONS
                    else (name, a, b)
                )
                actions.append(
                    StructureAction("add_entangler", position=position, gate=gate)
                )

    for i, gate in enumerate(parent.circuit):
        actions.append(StructureAction("delete", index=i))
        for alt in _replacements(gate, allowed, rotations, entanglers)[:2]:
            actions.append(StructureAction("replace", index=i, gate=alt))
        if len(parent.circuit) > 1:
            for position in _positions(rng, len(parent.circuit) - 1, 1):
                if position != i:
                    actions.append(StructureAction("move", index=i, position=position))
        wires = gate_wires(gate)
        if len(wires) == 2:
            for a, b in edges:
                if (a, b) == wires:
                    continue
                if gate[0] in TWO_ROTATIONS:
                    alt = (gate[0], a, b, 0.0)
                else:
                    alt = (gate[0], a, b)
                actions.append(StructureAction("rewire", index=i, gate=alt))
                break
        else:
            for q in range(n):
                if q == wires[0]:
                    continue
                if gate[0] in ("rx", "ry", "rz"):
                    alt = (gate[0], q, 0.0)
                else:
                    alt = (gate[0], q, None)
                actions.append(StructureAction("rewire", index=i, gate=alt))
                break

    # Recombination: graft one contiguous donor segment at a random point.
    for donor_index, donor in enumerate(donors or ()):
        circuit = tuple(
            tuple(gate) for gate in getattr(donor, "circuit", donor)
        )
        if not circuit:
            continue
        take = int(rng.integers(1, len(circuit) + 1))
        start = int(rng.integers(0, len(circuit) - take + 1))
        position = int(rng.integers(0, len(parent.circuit) + 1))
        actions.append(
            StructureAction(
                "recombine",
                position=position,
                donor=int(donor_index),
                segment=tuple(circuit[start : start + take]),
            )
        )

    # Filter by the exact native-lowered resource/coupling rules.
    legal = []
    for action in actions:
        try:
            child = apply_action(parent, action, parent.uid + 100000)
        except ValueError:
            continue
        if legal_circuit(child.circuit, cfg):
            legal.append(action)
    if not legal:
        return []
    train = [a for a in legal if a.kind == "train"]
    rest = [a for a in legal if a.kind != "train"]
    order = rng.permutation(len(rest)).tolist()
    rest = [rest[i] for i in order]
    return (train + rest)[:max_actions]
