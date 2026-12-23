"""Small matched-budget baseline tests (not a performance claim)."""
import math

import pytest

from experiments.baselines import METHODS, _hea_ansatz, run_one, summarize
from experiments.objectives import SampledObjective
from experiments.synthesis import resources as count_resources
from experiments.tasks import configuration


TASK = {
    "version": 2,
    "n_qubits": 2,
    "objective": {
        "type": "hamiltonian",
        "direction": "min",
        "offset": 0,
        "terms": [[1.0, "ZZ"], [1.0, "XX"]],
    },
}

RESOURCES = {
    "initial": "00",
    "seed": 0,
    "budget": 3000,
    "steps": 1,
    "depth": 8,
    "limit": 2,
    "gates": ["ry", "rz", "cx"],
    "edges": [[0, 1], [1, 0]],
}


def test_fixed_hea_is_legal_and_reproducible():
    obj = SampledObjective(TASK)
    cfg = configuration(TASK, RESOURCES)
    obj.space(cfg)
    first = _hea_ansatz(obj, cfg, layers=2)
    second = _hea_ansatz(obj, cfg, layers=2)
    assert first == second
    depth, two = count_resources(first, obj.n)
    assert depth <= cfg["depth"]
    assert two <= cfg["limit"]
    assert any(gate[0] in ("ry", "rz", "cx") for gate in first)
    assert any(gate[0] == "cx" for gate in first)


def test_baselines_are_correctly_scoped_and_reproducible():
    records = {}
    for method in METHODS:
        record, detail = run_one(
            TASK,
            RESOURCES,
            method,
            batch=64,
            hea_layers=1,
            dqas_layers=2,
        )
        records[method] = record
        assert record["budget"] == 3000
        assert 0 < record["spent"] <= 3000
        assert record["final_reserve"] == 300
        assert record["depth"] <= 8
        assert record["two"] <= 2
        assert 0.0 <= record["error"] <= 1.0
        assert math.isfinite(record["measured_value"])
        assert isinstance(detail, dict)
        assert len(record["gates"]) > 0

    # A repeat with the same task, resource seed and method must reproduce the
    # exact recorded final circuit and value (DeepQuantum is deterministic).
    repeat, _ = run_one(
        TASK,
        RESOURCES,
        "dqas",
        batch=64,
        hea_layers=1,
        dqas_layers=2,
    )
    assert repeat["gates"] == records["dqas"]["gates"]
    assert repeat["measured_value"] == records["dqas"]["measured_value"]
    assert repeat["spent"] == records["dqas"]["spent"]


def test_summarize_reports_uncertainty_and_success_rates():
    records = [
        {
            "method": "a",
            "error": 0.0,
            "energy": -2.0,
            "se": 0.01,
            "depth": 1,
            "two": 0,
            "spent": 1000,
            "seconds": 1.0,
        },
        {
            "method": "a",
            "error": 0.04,
            "energy": -1.8,
            "se": 0.02,
            "depth": 2,
            "two": 1,
            "spent": 1000,
            "seconds": 2.0,
        },
        {
            "method": "b",
            "error": 0.2,
            "energy": -1.0,
            "se": 0.05,
            "depth": 1,
            "two": 1,
            "spent": 1000,
            "seconds": 3.0,
        },
    ]
    rows = {row["method"]: row for row in summarize(records)}
    assert rows["a"]["runs"] == 2
    assert rows["a"]["error_mean"] == pytest.approx(0.02)
    assert rows["a"]["error_median"] == pytest.approx(0.02)
    assert rows["a"]["success_1pct"] == 0.5
    assert rows["a"]["success_5pct"] == 1.0
    assert rows["b"]["error_mean"] == pytest.approx(0.2)
    assert rows["b"]["success_1pct"] == 0.0
