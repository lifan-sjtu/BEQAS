from copy import deepcopy

from beqas.search import run_search


def test_fixed_seed_reproduces_numerical_result():
    config = {
        "task": {"type": "ising", "n_qubits": 2, "field": 1.0},
        "backend": {"device": "cpu"},
        "search": {
            "method": "M1",
            "budget": 512,
            "final_fraction": 0.125,
            "population_size": 2,
            "initial_depth": [1, 1],
            "max_depth": 6,
            "max_cnot": 3,
            "fixed_layers": 1,
            "initial_shots_per_group": 8,
            "refinement_shots_per_group": 8,
            "max_refinement_rounds": 1,
            "spsa_shots_per_group": 8,
            "spsa_steps": 1,
            "max_iterations": 2,
        },
    }
    left = run_search(deepcopy(config), 123)
    right = run_search(deepcopy(config), 123)
    assert left.selected.genome.canonical_hash() == right.selected.genome.canonical_hash()
    assert left.selected.theta == right.selected.theta
    assert left.final_estimate.energy == right.final_estimate.energy
    assert left.ledger.spent == right.ledger.spent

