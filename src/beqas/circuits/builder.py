from __future__ import annotations

import math

from .genome import Genome


def build_circuit(genome: Genome, basis: str | None = None):
    """Build a DeepQuantum circuit; basis rotations are applied after the Ansatz."""
    import deepquantum as dq

    circuit = dq.QubitCircuit(genome.n_qubits)
    for gate in genome.gates:
        if gate.type == "ry":
            circuit.ry(gate.qubits[0], float(gate.parameter))
        elif gate.type == "rz":
            circuit.rz(gate.qubits[0], float(gate.parameter))
        elif gate.type == "cnot":
            circuit.cnot(gate.qubits[0], gate.qubits[1])
        else:  # validation normally prevents this path
            raise ValueError(f"unsupported gate: {gate.type}")
    if basis is not None:
        if len(basis) != genome.n_qubits:
            raise ValueError("measurement basis length must match n_qubits")
        for wire, pauli in enumerate(basis.upper()):
            if pauli == "X":
                circuit.h(wire)
            elif pauli == "Y":
                # Rz(-pi/2) is S-dagger up to a global phase.
                circuit.rz(wire, -math.pi / 2)
                circuit.h(wire)
            elif pauli not in {"Z", "I"}:
                raise ValueError(f"invalid measurement basis: {pauli}")
    return circuit

