import math

import numpy as np
import pytest

from beqas.circuits import (
    build_dag,
    cancel_self_inverse,
    compile_circuit,
    lower_rzz,
    lower_swaps,
    merge_same_axis,
    remove_zero_rotations,
    route,
)
from experiments.synthesis import simulate, state


def fidelity(n, initial, left, right):
    a = simulate(n, initial, left)
    b = simulate(n, initial, right)
    return abs(np.vdot(a, b)) ** 2


def test_dag_tracks_wire_dependencies():
    gates = [
        ("ry", 0, 0.1),
        ("cx", 0, 1),
        ("rz", 1, 0.2),
        ("cx", 0, 1),
    ]
    dag = build_dag(gates, 2)
    assert dag.levels == (1, 2, 3, 4)
    assert dag.predecessors == ((), (0,), (1,), (1, 2))
    assert dag.depth == 4


def test_local_simplification_removes_identities_and_redundant_rotations():
    assert remove_zero_rotations([("ry", 0, 0.0), ("rz", 0, 0.4)]) == [
        ("rz", 0, 0.4)
    ]
    merged = merge_same_axis([("ry", 0, 0.2), ("ry", 0, 0.1), ("rx", 0, 0.3)])
    assert merged[0][2] == pytest.approx(0.3)
    assert merge_same_axis([("ry", 0, 0.2), ("ry", 0, -0.2)]) == []
    assert cancel_self_inverse([("h", 0, None), ("h", 0, None)]) == []
    assert cancel_self_inverse([("cx", 0, 1), ("cx", 1, 0)]) != []
    assert cancel_self_inverse([("cx", 0, 1), ("cx", 0, 1)]) == []


def test_rzz_and_swap_lowerings_preserve_state():
    import deepquantum as dq
    import torch

    initial = state("plus", 3)
    theta = 0.73
    lower = lower_rzz([("rzz", 0, 2, theta)])
    assert [gate[0] for gate in lower] == ["cx", "rz", "cx"]
    with torch.no_grad():
        circuit = dq.QubitCircuit(
            3, init_state=torch.tensor(initial, dtype=torch.cfloat)
        )
        circuit.rzz([0, 2], theta)
        exact = circuit().detach().cpu().numpy().reshape(-1)
        exact = exact / np.linalg.norm(exact)
    produced = simulate(3, initial, lower)
    assert abs(np.vdot(exact, produced)) ** 2 == pytest.approx(1.0, abs=1e-6)

    # Non-adjacent SWAP is expanded and then routed; the final state must match.
    compiled = compile_circuit(
        [("swap", 0, 2)],
        3,
        [(0, 1), (1, 0), (1, 2), (2, 1)],
    )
    assert [gate[0] for gate in compiled["gates"]].count("swap") == 0
    assert compiled["swaps"] >= 2
    assert fidelity(3, initial, [("swap", 0, 2)], compiled["gates"]) == pytest.approx(
        1.0, abs=1e-9
    )


def test_route_non_adjacent_cnot_and_restore_mapping():
    edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
    gates = [("h", 0, None), ("cx", 0, 2), ("rz", 2, 0.3)]
    routed, mapping, swaps = route(gates, 3, edges, restore_mapping=True)
    assert mapping == [0, 1, 2]
    assert swaps == 2
    assert [gate[0] for gate in routed].count("swap") == 2
    assert fidelity(3, state("plus", 3), gates, routed) == pytest.approx(
        1.0, abs=1e-9
    )

    # Without restoring, the returned map records where each logical qubit is.
    _, mapping, swaps = route(gates, 3, edges, restore_mapping=False)
    assert mapping == [1, 0, 2]
    assert swaps == 1


def test_compile_circuit_with_rzz_and_non_adjacent_two_qubit_gate():
    edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
    gates = [("ry", 0, 0.4), ("rzz", 0, 2, 0.6), ("h", 2, None)]
    expanded = [("ry", 0, 0.4), ("cx", 0, 2), ("rz", 2, 0.6), ("cx", 0, 2), ("h", 2, None)]
    compiled = compile_circuit(gates, 3, edges)
    assert compiled["mapping"] == [0, 1, 2]
    assert compiled["two"] >= 1
    assert compiled["depth"] >= 1
    assert fidelity(3, state("plus", 3), expanded, compiled["gates"]) == pytest.approx(
        1.0, abs=1e-9
    )


def test_router_rejects_reversed_directed_edge():
    with pytest.raises(ValueError, match="directed CX"):
        route([("cx", 2, 0)], 3, [(0, 2)])
