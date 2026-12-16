import math

import numpy as np

from beqas.backends import DeepQuantumBackend
from beqas.budget import BudgetLedger
from beqas.circuits import GateSpec, Genome
from beqas.quantum import Evaluator, Hamiltonian, PauliTerm, group_qwc


def test_single_qubit_xyz_eigenstates():
    backend = DeepQuantumBackend()
    rng = np.random.default_rng(7)
    assert backend.sample(Genome(1), "Z", 64, rng) == {"0": 64}
    plus_x = Genome(1, (GateSpec.rotation("ry", 0, math.pi / 2),))
    assert backend.sample(plus_x, "X", 64, rng) == {"0": 64}
    plus_y = Genome(
        1,
        (
            GateSpec.rotation("ry", 0, math.pi / 2),
            GateSpec.rotation("rz", 0, math.pi / 2),
        ),
    )
    assert backend.sample(plus_y, "Y", 64, rng) == {"0": 64}


def test_bell_cnot_direction_and_bit_order():
    backend = DeepQuantumBackend()
    bell = Genome(
        2,
        (
            GateSpec.rotation("ry", 0, math.pi / 2),
            GateSpec.cnot(0, 1),
        ),
    )
    counts = backend.sample(bell, "ZZ", 2000, np.random.default_rng(10))
    assert set(counts) <= {"00", "11"}
    assert abs(counts.get("00", 0) / 2000 - 0.5) < 0.06
    q0_one = Genome(2, (GateSpec.rotation("ry", 0, math.pi),))
    assert backend.sample(q0_one, "ZZ", 32, np.random.default_rng(11)) == {"10": 32}


def test_two_group_hamiltonian_finite_shot_energy():
    backend = DeepQuantumBackend()
    hamiltonian = Hamiltonian(
        2,
        (
            PauliTerm(1.0, "ZZ"),
            PauliTerm(0.5, "XI"),
            PauliTerm(0.5, "IX"),
        ),
    )
    groups = group_qwc(hamiltonian)
    plus_plus = Genome(
        2,
        (
            GateSpec.rotation("ry", 0, math.pi / 2),
            GateSpec.rotation("ry", 1, math.pi / 2),
        ),
    )
    from beqas.circuits import Candidate

    evaluator = Evaluator(hamiltonian, groups, backend, BudgetLedger(9000, 500))
    estimate = evaluator.evaluate(
        Candidate.create(plus_plus),
        {group.group_id: 4000 for group in groups},
        purpose="two-group-test",
        rng=np.random.default_rng(99),
    )
    assert abs(estimate.energy - 1.0) < 0.06

