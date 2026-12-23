import math

import numpy as np
import pytest

from beqas.backends import DeepQuantumBackend
from beqas.circuits import GateSpec, Genome
from beqas.quantum import NoiseModel


def test_noise_model_parsing_and_validation():
    model = NoiseModel.from_id(
        "depolarizing=0.01, amp_damp=0.02, phase_damp=0.03, readout=0.04"
    )
    assert model.as_dict() == {
        "depolarizing": 0.01,
        "amplitude_damping": 0.02,
        "phase_damping": 0.03,
        "readout_error": 0.04,
    }
    assert model.label() == (
        "depolarizing=0.01,amplitude_damping=0.02,"
        "phase_damping=0.03,readout_error=0.04"
    )
    assert NoiseModel.from_id("ideal").is_ideal
    assert NoiseModel.from_id("phase_damp=0.1").phase_damping == pytest.approx(0.1)
    assert NoiseModel().channel_angle(0.25) == pytest.approx(math.asin(0.5))

    for value in (
        "",
        "unknown=0.1",
        "depolarizing",
        "depolarizing=1.0,depolarizing=0.2",
        "depolarizing=2.0",
        "depolarizing=-0.1",
        "depolarizing=nan",
        "depolarizing=abc",
    ):
        with pytest.raises(ValueError):
            NoiseModel.from_id(value)


def test_noise_backend_channels_are_charged_counts_only():
    excited = Genome(1, (GateSpec.rotation("ry", 0, math.pi),))
    ideal = DeepQuantumBackend()
    assert ideal.sample(excited, "Z", 64, np.random.default_rng(1)) == {"1": 64}
    assert "noise" not in ideal.backend_id

    damped = DeepQuantumBackend(noise_id="amplitude_damping=1")
    assert damped.sample(excited, "Z", 64, np.random.default_rng(2)) == {"0": 64}
    assert "noise:amplitude_damping=1" in damped.backend_id

    flipped = DeepQuantumBackend(noise_id="readout_error=1")
    assert flipped.sample(excited, "Z", 64, np.random.default_rng(3)) == {"0": 64}


def test_depolarizing_channel_keeps_normalized_counts():
    bell = Genome(
        2,
        (
            GateSpec.rotation("ry", 0, math.pi / 2),
            GateSpec.cnot(0, 1),
        ),
    )
    backend = DeepQuantumBackend(
        noise_id="depolarizing=0.2,amplitude_damping=0.02,readout=0.03"
    )
    counts = backend.sample(bell, "ZZ", 500, np.random.default_rng(8))
    assert sum(counts.values()) == 500
    assert all(set(value) <= set("01") for value in counts)
    assert len(counts) > 1
