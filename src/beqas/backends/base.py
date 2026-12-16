from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from beqas.circuits import Genome


class SamplingBackend(Protocol):
    backend_id: str
    noise_id: str

    def sample(
        self,
        genome: Genome,
        basis: str,
        shots: int,
        rng: np.random.Generator,
    ) -> dict[str, int]:
        """Return counts only; exact probabilities must not leave the backend."""

