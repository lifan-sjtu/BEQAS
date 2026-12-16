import math

from beqas.analysis.exact import exact_circuit_energy, exact_ground_energy
from beqas.circuits import GateSpec, Genome
from beqas.quantum.hamiltonian import Hamiltonian, PauliTerm


def test_exact_diagnostic_known_values():
    hamiltonian = Hamiltonian(1, (PauliTerm(1.0, "Z"),))
    assert math.isclose(exact_circuit_energy(Genome(1), hamiltonian), 1.0, abs_tol=1e-7)
    flipped = Genome(1, (GateSpec.rotation("ry", 0, math.pi),))
    assert math.isclose(exact_circuit_energy(flipped, hamiltonian), -1.0, abs_tol=1e-6)
    assert exact_ground_energy(hamiltonian) == -1.0

