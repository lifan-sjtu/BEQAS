"""Small hardware-aware compiler for BEQAS gate tuples.

The routines mirror the useful parts of Qiskit's DAG/coupling-map flow and
BQSKit-style local synthesis without adding those projects as dependencies:

* build a DAG and topological layers;
* cancel self-inverse gates, remove zero rotations and merge same-axis rotations;
* lower RZZ and SWAP to native CX/RZ gates;
* route non-adjacent two-qubit gates with shortest-path SWAPs, restoring the
  logical-to-physical mapping at the end.

Gate tuples are ``(name, a, b)`` where ``b`` is a target qubit for two-qubit
gates and an angle (or ``None``) for single-qubit gates.  ``("rzz", a, b,
theta)`` is accepted by :func:`compile_circuit` and lowered first.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

TWO = frozenset({"cx", "cz", "swap"})
ROTATIONS = frozenset({"rx", "ry", "rz"})
SELF_INVERSE = frozenset({"h", "x", "y", "z", "cx", "cz", "swap"})


@dataclass(frozen=True, slots=True)
class GateDAG:
    gates: tuple[tuple, ...]
    predecessors: tuple[tuple[int, ...], ...]
    levels: tuple[int, ...]

    @property
    def depth(self) -> int:
        return max(self.levels, default=0)


def build_dag(gates, n_qubits: int) -> GateDAG:
    gates = tuple(gates)
    last: dict[int, int] = {}
    predecessors: list[tuple[int, ...]] = []
    levels: list[int] = []
    for index, gate in enumerate(gates):
        name, a, b = gate
        wires = (a, b) if name in TWO else (a,)
        if any(not 0 <= q < n_qubits for q in wires):
            raise ValueError("gate qubit out of range")
        pred = tuple(sorted({last[q] for q in wires if q in last}))
        predecessors.append(pred)
        levels.append(1 + max((levels[item] for item in pred), default=0))
        for q in wires:
            last[q] = index
    return GateDAG(gates, tuple(predecessors), tuple(levels))


def remove_zero_rotations(gates, eps: float = 1e-12):
    out = []
    for gate in gates:
        if gate[0] in ROTATIONS and abs(float(gate[2])) <= eps:
            continue
        out.append(gate)
    return out


def merge_same_axis(gates, eps: float = 1e-12):
    """Merge immediately adjacent rotations of the same axis on the same qubit."""
    out: list[tuple] = []
    for gate in gates:
        if (
            out
            and gate[0] in ROTATIONS
            and out[-1][0] == gate[0]
            and out[-1][1] == gate[1]
            and not (out[-1][2] is None or gate[2] is None)
        ):
            angle = float(out[-1][2]) + float(gate[2])
            if abs(angle) <= eps:
                out.pop()
            else:
                out[-1] = (gate[0], gate[1], angle)
            continue
        out.append(gate)
    return out


def cancel_self_inverse(gates):
    out: list[tuple] = []
    for gate in gates:
        if gate[0] in SELF_INVERSE and out and out[-1][:2] == gate[:2] and out[-1][0] == gate[0]:
            out.pop()
        else:
            out.append(gate)
    return out


def lower_rzz(gates):
    """RZZ(a,b,theta) = CX(a,b) RZ(b,theta) CX(a,b)."""
    out = []
    for gate in gates:
        if gate[0] != "rzz":
            out.append(gate)
            continue
        if len(gate) != 4:
            raise ValueError("RZZ requires an angle")
        _, a, b, theta = gate
        if abs(float(theta)) > 1e-12:
            out.extend([("cx", a, b), ("rz", b, float(theta)), ("cx", a, b)])
    return out


def lower_swaps(gates, edges=None):
    """Expand SWAP into three CX gates.

    Adjacency is not required here: the router can route each expanded CX
    through the coupling map.  ``edges`` is accepted for backwards compatibility
    with callers that passed it explicitly.
    """
    out = []
    for gate in gates:
        if gate[0] != "swap":
            out.append(gate)
            continue
        _, a, b = gate
        if a == b:
            raise ValueError("SWAP requires two distinct qubits")
        out.extend([("cx", a, b), ("cx", b, a), ("cx", a, b)])
    return out


def _adjacency(n_qubits: int, edges) -> dict[int, list[int]]:
    graph = {q: set() for q in range(n_qubits)}
    for a, b in edges:
        if a == b or not 0 <= a < n_qubits or not 0 <= b < n_qubits:
            raise ValueError("invalid coupling edge")
        graph[a].add(b)
        graph[b].add(a)
    return {q: sorted(neighbours) for q, neighbours in graph.items()}


def _shortest_path(start: int, goal: int, graph: dict[int, list[int]]) -> list[int]:
    if start == goal:
        return [start]
    previous = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbour in graph[node]:
            if neighbour in previous:
                continue
            previous[neighbour] = node
            if neighbour == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                return list(reversed(path))
            queue.append(neighbour)
    raise ValueError("coupling graph is disconnected")


def route(gates, n_qubits: int, edges, *, restore_mapping: bool = True):
    """Route two-qubit gates; returns ``(gates, mapping, swaps)``."""
    accepted = {tuple(edge) for edge in edges}
    graph = _adjacency(n_qubits, edges)
    mapping = list(range(n_qubits))
    out: list[tuple] = []
    swaps = 0

    def swap_physical(left: int, right: int) -> None:
        nonlocal swaps
        if left == right:
            return
        out.append(("swap", left, right))
        swaps += 1
        logical_left = mapping.index(left)
        logical_right = mapping.index(right)
        mapping[logical_left], mapping[logical_right] = right, left

    for gate in gates:
        name, a, b = gate
        if name not in TWO:
            out.append(gate)
            continue
        if name == "swap":
            raise ValueError("lower SWAP before routing")
        physical_a, physical_b = mapping[a], mapping[b]
        while True:
            path = _shortest_path(physical_a, physical_b, graph)
            if len(path) == 2:
                break
            swap_physical(physical_a, path[1])
            physical_a = path[1]
        if name == "cx" and (physical_a, physical_b) not in accepted:
            # ``edges`` is normally bidirectional; fail loudly instead of silently
            # reversing the logical CNOT.
            raise ValueError("directed CX orientation is unsupported by this router")
        out.append((name, physical_a, physical_b))

    if restore_mapping:
        for logical in range(n_qubits):
            physical = mapping[logical]
            if physical != logical:
                swap_physical(physical, logical)
    return out, mapping, swaps


def compile_circuit(
    gates,
    n_qubits: int,
    edges,
    *,
    native: set[str] | None = None,
    restore_mapping: bool = True,
):
    """Run local simplification and routing; return gates plus statistics."""
    original = list(gates)
    lowered = lower_rzz(original)
    simplified = merge_same_axis(
        cancel_self_inverse(remove_zero_rotations(lowered))
    )
    # The router works on one- and two-qubit primitive gates.  Expanding SWAP
    # here lets it route even a non-adjacent SWAP; ``native`` is kept in the
    # signature for future gate-set selection.
    simplified = lower_swaps(simplified, edges)
    routed, mapping, swaps = route(simplified, n_qubits, edges, restore_mapping=restore_mapping)
    # Routing inserts SWAP gates.  Expand those as well so the compiled output
    # contains only the primitive one- and two-qubit gates understood by the
    # backend; this does not change the logical-to-physical mapping recorded
    # above.
    final = cancel_self_inverse(
        merge_same_axis(remove_zero_rotations(lower_swaps(routed)))
    )
    dag = build_dag(final, n_qubits)
    return dict(
        gates=final,
        mapping=mapping,
        depth=dag.depth,
        two=sum(gate[0] in TWO for gate in final),
        swaps=swaps,
        removed=len(original) - len(final),
    )
