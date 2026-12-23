import math
import numpy as np
import pytest

from beqas.circuits.operator_pool import (
    as_qasm,
    count_resources,
    gate_angle,
    gate_wires,
    legal_circuit,
    lower_gates,
    module_pool,
)
from beqas.optimization import Trial
from experiments.synthesis import simulate, state


@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
def test_two_qubit_rotation_lowering_preserves_state(name):
    gate = (name, 0, 1, 0.73)
    initial = state("00", 2)
    direct = simulate(2, initial, [gate])
    lowered = simulate(2, initial, lower_gates([gate]))
    assert abs(np.vdot(direct, lowered)) == pytest.approx(1.0, abs=1e-8)


def test_swap_lowering_and_resources():
    initial = state("10", 2)
    direct = simulate(2, initial, [("swap", 0, 1)])
    lowered = simulate(2, initial, lower_gates([("swap", 0, 1)]))
    assert abs(np.vdot(direct, lowered)) == pytest.approx(1.0, abs=1e-8)
    assert gate_wires(("rzz", 2, 5, 0.1)) == (2, 5)
    assert gate_angle(("rxx", 0, 1, 0.25)) == pytest.approx(0.25)
    assert gate_angle(("ry", 0, 0.4)) == pytest.approx(0.4)
    assert gate_angle(("cx", 0, 1)) is None

    cfg = dict(
        n=2,
        gates=["h", "cx", "rz"],
        edges=[[0, 1], [1, 0]],
        depth=8,
        limit=4,
    )
    assert legal_circuit([("rxx", 0, 1, 0.4)], cfg)
    assert count_resources([("rxx", 0, 1, 0.4)], 2, native=cfg["gates"]) == (5, 2)
    assert count_resources([("rxx", 0, 1, 0.0)], 2, native=cfg["gates"]) == (0, 0)
    assert count_resources(
        [("rxx", 0, 1, 0.0)], 2, native=cfg["gates"], keep_identity=True
    ) == (5, 2)
    assert legal_circuit([("rxx", 0, 1, 0.0)], cfg)
    assert {"rxx", "ryy", "rzz"} <= set(module_pool(cfg)["entanglers"])
    qasm = as_qasm([("rxx", 0, 1, 0.4)], 2)
    assert qasm.startswith("OPENQASM 2.0;")
    assert "cx q[0],q[1];" in qasm
    assert "h q[0];" in qasm


def test_four_tuple_gates_keep_stable_parameter_state():
    trial = Trial.create([("rxx", 0, 1, 0.4), ("ry", 0, 0.2), ("rzz", 0, 1, 0.3)])
    assert trial.params == {
        trial.ids[0]: pytest.approx(0.4),
        trial.ids[1]: pytest.approx(0.2),
        trial.ids[2]: pytest.approx(0.3),
    }
    bound = trial.bind({trial.ids[0]: 0.7, trial.ids[2]: -0.1})
    assert bound[0] == ("rxx", 0, 1, 0.7)
    assert bound[2] == ("rzz", 0, 1, -0.1)

    child = trial.child(9, [0, ("rzz", 0, 1, 0.0)])
    assert child.circuit[0] == trial.circuit[0]
    assert child.ids[0] == trial.ids[0]
    assert child.ids[1] == f"9.1"
    assert child.params[child.ids[1]] == 0.0
    assert child.steps == trial.steps
    assert not child.spsa_state or all(k in trial.ids for k in child.spsa_state)
