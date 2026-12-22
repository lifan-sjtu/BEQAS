import numpy as np
from experiments.variance import projector
from beqas.trainability import classify
from experiments.synthesis import simulate, state


def test_identity_growth_and_reference():
    angles = np.zeros((1, 3, 4))
    angles[0, 0] = [0.3, 0.9, 0.2, 0.6]
    gates = [("ry", i, float(v)) for i, v in enumerate(angles[0, 0])]
    gates.extend(("cx", i, i + 1) for i in range(3))
    expected = abs(simulate(4, state("zero", 4), gates)[0]) ** 2
    assert np.isclose(projector(angles, 0, True)[0], expected)
    assert np.isclose(projector(angles[:, :1], 0)[0], expected)


def test_noise_is_not_convergence():
    assert classify(0.1, 0.2, 0, False) == "noisy"
    assert classify(0.1, 0.2, 4, False) == "stalled"
    assert classify(0.1, 0.2, 4, True) == "converged"
