from copy import deepcopy

from beqas.search import run_search


def _small_b2_config():
    return {
        "task": {"type": "ising", "n_qubits": 2, "field": 1.0},
        "backend": {"device": "cpu"},
        "search": {
            "method": "B2",
            "budget": 2000,
            "final_fraction": 0.1,
            "population_size": 3,
            "initial_depth": [1, 1],
            "max_depth": 6,
            "max_cnot": 3,
            "fixed_layers": 1,
            "initial_shots_per_group": 8,
            "refinement_shots_per_group": 8,
            "max_refinement_rounds": 1,
            "spsa_shots_per_group": 8,
            "spsa_steps": 1,
            "max_iterations": 1,
            "parent_selection": "tournament",
            "parent_tournament_size": 2,
        },
    }


def test_b2_selects_parent_from_active_population_and_logs_selection():
    config = _small_b2_config()
    result = run_search(deepcopy(config), 7)
    events = result.events
    initial_ids = {
        event["candidate_id"]
        for event in events
        if event["type"] == "candidate_evaluated" and event["stage"] == "initial"
    }
    screens = [
        event
        for event in events
        if event["type"] == "candidate_evaluated" and event["stage"] == "screen"
    ]
    assert initial_ids
    assert screens
    for event in screens:
        assert event["parent_selection"] == "tournament"
        assert event["parent_tournament_size"] == 2
        assert event["parent_id"] in initial_ids
        assert event["parent_pool_size"] == len(initial_ids)
    assert result.ledger.spent <= result.ledger.limit
    assert result.termination_reason
