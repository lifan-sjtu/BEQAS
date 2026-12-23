from __future__ import annotations

from importlib.metadata import version
import math

import numpy as np

from beqas.circuits import Genome, build_circuit
from beqas.quantum.noise import NoiseModel


class DeepQuantumBackend:
    """Finite-shot simulator backed by DeepQuantum.

    Ideal runs use a state vector.  Noisy runs use a density matrix and apply
    the configured DeepQuantum channels after every gate.  In both cases only
    classical counts leave :meth:`sample`; search code cannot read amplitudes
    or exact probabilities.
    """

    def __init__(self, *, device: str = "cpu", noise_id: str = "ideal") -> None:
        if device != "cpu":
            raise ValueError("the validated required path is CPU; GPU is not enabled")
        self.device = device
        self.model = NoiseModel.from_id(noise_id)
        self.noise_id = self.model.label()
        self.backend_id = (
            f"deepquantum-{version('deepquantum')}-{device}"
            + ("" if self.model.is_ideal else f"-noise:{self.noise_id}")
        )

    def sample(
        self,
        genome: Genome,
        basis: str,
        shots: int,
        rng: np.random.Generator,
    ) -> dict[str, int]:
        if shots <= 0:
            raise ValueError("shots must be positive")
        if self.model.is_ideal:
            probabilities = self._ideal_probabilities(genome, basis)
        else:
            probabilities = self._noisy_probabilities(genome, basis)
        probabilities = probabilities.astype(np.float64, copy=False)
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("DeepQuantum returned invalid probabilities")
        probabilities /= total

        if self.model.readout_error:
            probabilities = self._readout(probabilities, genome.n_qubits)
        samples = rng.choice(probabilities.size, size=shots, replace=True, p=probabilities)
        values, frequencies = np.unique(samples, return_counts=True)
        width = genome.n_qubits
        counts = {
            format(int(value), f"0{width}b"): int(count)
            for value, count in zip(values, frequencies)
        }
        if sum(counts.values()) != shots:
            raise RuntimeError("backend counts do not add up to requested shots")
        return counts

    @staticmethod
    def _ideal_probabilities(genome: Genome, basis: str) -> np.ndarray:
        state = build_circuit(genome, basis)()
        amplitudes = state.detach().cpu().numpy().reshape(-1)
        return np.abs(amplitudes) ** 2

    def _noisy_probabilities(self, genome: Genome, basis: str) -> np.ndarray:
        import deepquantum as dq
        import torch

        circuit = dq.QubitCircuit(genome.n_qubits, den_mat=True)
        channel_specs = (
            ("depolarizing", self.model.depolarizing),
            ("amp_damp", self.model.amplitude_damping),
            ("phase_damp", self.model.phase_damping),
        )
        angles = {
            name: torch.tensor([self.model.channel_angle(strength)], dtype=torch.float32)
            for name, strength in channel_specs
            if strength
        }
        for gate in genome.gates:
            if gate.type == "ry":
                circuit.ry(gate.qubits[0], float(gate.parameter))
            elif gate.type == "rz":
                circuit.rz(gate.qubits[0], float(gate.parameter))
            elif gate.type == "cnot":
                circuit.cnot(gate.qubits[0], gate.qubits[1])
            else:  # validation normally prevents this path
                raise ValueError(f"unsupported gate: {gate.type}")
            for wire in gate.qubits:
                for name, _ in channel_specs:
                    if name in angles:
                        getattr(circuit, name)(wire, inputs=angles[name])
        for wire, pauli in enumerate(basis.upper()):
            if pauli == "X":
                circuit.h(wire)
            elif pauli == "Y":
                circuit.rz(wire, -math.pi / 2)
                circuit.h(wire)
            elif pauli not in {"Z", "I"}:
                raise ValueError(f"invalid measurement basis: {pauli}")
        state = circuit()
        density = state.detach().cpu().numpy().reshape(2**genome.n_qubits, -1)
        probabilities = np.clip(np.diag(density).real, 0.0, None)
        return probabilities

    def _readout(self, probabilities: np.ndarray, n_qubits: int) -> np.ndarray:
        out = probabilities.astype(np.float64, copy=True)
        p = float(self.model.readout_error)
        indices = np.arange(out.size)
        for wire in range(n_qubits):
            # ``format(index, "0nb")`` puts qubit 0 at the left (most significant bit).
            mask = 1 << (n_qubits - 1 - wire)
            out = (1.0 - p) * out + p * out[indices ^ mask]
        return out
