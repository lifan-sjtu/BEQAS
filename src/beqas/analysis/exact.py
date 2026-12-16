from __future__ import annotations

import numpy as np

from beqas.circuits import Genome, build_circuit
from beqas.quantum.hamiltonian import Hamiltonian


_PAULI = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def hamiltonian_matrix(hamiltonian: Hamiltonian) -> np.ndarray:
    dimension = 2**hamiltonian.n_qubits
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    for term in hamiltonian.terms:
        operator = np.array([[1.0 + 0j]])
        for pauli in term.pauli:
            operator = np.kron(operator, _PAULI[pauli])
        matrix += term.coefficient * operator
    return matrix


def exact_circuit_energy(genome: Genome, hamiltonian: Hamiltonian) -> float:
    circuit = build_circuit(genome)
    state = circuit().detach().cpu().numpy().reshape(-1).astype(np.complex128)
    matrix = hamiltonian_matrix(hamiltonian)
    return float(np.real(np.vdot(state, matrix @ state)))


def exact_ground_energy(hamiltonian: Hamiltonian) -> float:
    return float(np.linalg.eigvalsh(hamiltonian_matrix(hamiltonian))[0].real)

