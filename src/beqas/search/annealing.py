"""CPU simulation of finite-time transverse-field annealing over parent indices."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=3)
def _mixers(size):
    # H_driver = -sum X_i. All its bit-flip terms commute.
    flips = np.zeros((size, size))
    indices = np.arange(size)
    for bit in range(size.bit_length() - 1):
        flips[indices, indices ^ (1 << bit)] = 1
    values, vectors = np.linalg.eigh(flips)
    return tuple((vectors * np.exp(1j * (1 - s) * DT * values)) @ vectors.T
                 for s in SCHEDULE)


STEPS = 32
DT = 4.0 / STEPS
SCHEDULE = (np.arange(STEPS) + 0.5) / STEPS


def choose_parent(candidates, rng):
    """Sample one parent from at most eight previously measured candidates."""
    count = len(candidates)
    if count == 1:
        return 0, 1.0
    size = 1 << (count - 1).bit_length()
    scores = np.array([item.score for item in candidates])
    # Lower cost is better. Penalize unused basis states.
    cost = np.full(size, 2.0)
    spread = np.ptp(scores)
    cost[:count] = (scores.max() - scores) / spread if spread else 0.0
    state = np.full(size, 1 / np.sqrt(size), dtype=complex)
    # Symmetric split-step evolution of (1-s) H_driver + s diag(cost).
    for s, mixer in zip(SCHEDULE, _mixers(size)):
        phase = np.exp(-0.5j * DT * s * cost)
        state = phase * (mixer @ (phase * state))
    probabilities = np.abs(state[:count]) ** 2
    probabilities /= probabilities.sum()
    index = int(rng.choice(count, p=probabilities))
    return index, float(probabilities[index])
