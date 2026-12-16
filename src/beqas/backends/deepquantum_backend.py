from __future__ import annotations

from importlib.metadata import version

import numpy as np

from beqas.circuits import Genome, build_circuit


class DeepQuantumBackend:
    """Ideal finite-shot simulator backed by a DeepQuantum state vector.

    The state vector is used only inside :meth:`sample` to draw classical random
    samples.  Search code receives counts and cannot access exact probabilities.
    """

    def __init__(self, *, device: str = "cpu", noise_id: str = "ideal") -> None:
        if device != "cpu":
            raise ValueError("the validated required path is CPU; GPU is not enabled")
        if noise_id != "ideal":
            raise ValueError("noise simulation has not been validated in this release")
        self.device = device
        self.noise_id = noise_id
        self.backend_id = f"deepquantum-{version('deepquantum')}-{device}"

    def sample(
        self,
        genome: Genome,
        basis: str,
        shots: int,
        rng: np.random.Generator,
    ) -> dict[str, int]:
        if shots <= 0:
            raise ValueError("shots must be positive")
        circuit = build_circuit(genome, basis)
        state = circuit()
        amplitudes = state.detach().cpu().numpy().reshape(-1)
        probabilities = np.abs(amplitudes) ** 2
        probabilities = probabilities.astype(np.float64, copy=False)
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("DeepQuantum returned an invalid state")
        probabilities /= total
        samples = rng.choice(probabilities.size, size=shots, replace=True, p=probabilities)
        values, frequencies = np.unique(samples, return_counts=True)
        width = genome.n_qubits
        counts = {format(int(value), f"0{width}b"): int(count) for value, count in zip(values, frequencies)}
        if sum(counts.values()) != shots:
            raise RuntimeError("backend counts do not add up to requested shots")
        return counts

