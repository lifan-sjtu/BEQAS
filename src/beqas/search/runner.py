from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np

from beqas.backends import DeepQuantumBackend
from beqas.budget import BudgetLedger
from beqas.circuits import Candidate
from beqas.evolution import crossover, fixed_ansatz, initialize_population, mutate, random_genome, select_diverse
from beqas.quantum import (
    EnergyEstimate,
    Evaluator,
    allocate_shots,
    group_qwc,
    optimize_spsa,
)

from .config import validate_config


@dataclass(frozen=True, slots=True)
class SearchResult:
    method: str
    seed: int
    selected: Candidate
    search_estimate: EnergyEstimate
    final_estimate: EnergyEstimate
    ledger: BudgetLedger
    events: tuple[dict[str, object], ...]
    termination_reason: str
    candidates_evaluated: int


def run_search(
    config: dict[str, Any],
    seed: int,
    *,
    event_sink: Callable[[dict[str, object]], None] | None = None,
) -> SearchResult:
    validate_config(config)
    task = config["task"]
    search = config["search"]
    method = str(search.get("method", "M1")).upper()
    n_qubits = int(task["n_qubits"])
    rng = np.random.default_rng(seed)
    events: list[dict[str, object]] = []

    def emit(event: dict[str, object]) -> None:
        enriched = {"timestamp": time.time(), **event}
        events.append(enriched)
        if event_sink:
            event_sink(enriched)

    from beqas.quantum.hamiltonian import from_task
    hamiltonian = from_task(task)
    space = search.get("space")
    groups = group_qwc(hamiltonian)
    budget = int(search["budget"])
    reserved_final = max(len(groups), int(round(budget * float(search.get("final_fraction", 0.1)))))
    ledger = BudgetLedger(budget, reserved_final)
    backend = DeepQuantumBackend(device=str(config.get("backend", {}).get("device", "cpu")))
    evaluator = Evaluator(hamiltonian, groups, backend, ledger, event_sink=emit)

    max_depth = int(search.get("max_depth", 12))
    max_cnot = int(search.get("max_cnot", 8))
    population_size = int(search.get("population_size", 8))
    initial_depth = tuple(int(x) for x in search.get("initial_depth", [1, 3]))
    initial_shots = int(search["initial_shots_per_group"])
    spsa_shots = int(search["spsa_shots_per_group"])
    spsa_steps = int(search.get("spsa_steps", 1))
    max_iterations = int(search.get("max_iterations", 100))
    initial_allocation = {group.group_id: initial_shots for group in groups}
    initial_cost = sum(initial_allocation.values())

    if method == "B0":
        genome = fixed_ansatz(
            n_qubits,
            layers=int(search.get("fixed_layers", 1)),
            max_depth=max_depth,
            max_cnot=max_cnot,
        )
        population = [Candidate.create(genome, stage="fixed-ansatz")]
    else:
        population = initialize_population(
            population_size,
            n_qubits,
            rng,
            space=space,
            initial_depth=(initial_depth[0], initial_depth[1]),
            max_depth=max_depth,
            max_cnot=max_cnot,
        )

    records: dict[str, tuple[Candidate, EnergyEstimate]] = {}
    for candidate in population:
        if not ledger.can_reserve(initial_cost, "search"):
            break
        estimate = evaluator.evaluate(
            candidate,
            initial_allocation,
            purpose=f"initial:{candidate.candidate_id}",
            rng=rng,
        )
        records[candidate.candidate_id] = (candidate, estimate)
        emit(
            {
                "type": "candidate_evaluated",
                "stage": "initial",
                "candidate_id": candidate.candidate_id,
                "parent_id": candidate.parent_id,
                "energy": estimate.energy,
                "lower": estimate.lower,
                "upper": estimate.upper,
                "depth": candidate.genome.depth,
                "cnot_count": candidate.genome.cnot_count,
                "parameter_count": candidate.genome.parameter_count,
                "genome": candidate.genome.to_dict(),
                "shots": estimate.shots,
                "spent": ledger.spent,
            }
        )
    if not records:
        raise RuntimeError("budget is too small for one initial candidate")
    population = [candidate for candidate in population if candidate.candidate_id in records]
    initial_incumbent, initial_incumbent_estimate = min(records.values(), key=lambda item: item[1].energy)
    emit(
        {
            "type": "selection_decision",
            "iteration": 0,
            "candidate_id": initial_incumbent.candidate_id,
            "decision": "initial_point_ranking",
            "eliminated": False,
            "active_population": len(records),
            "incumbent_id": initial_incumbent.candidate_id,
            "incumbent_energy": initial_incumbent_estimate.energy,
            "incumbent_genome": initial_incumbent.genome.to_dict(),
            "spent": ledger.spent,
        }
    )
    termination_reason = "max_iterations"
    minimum_candidate_cost = initial_cost + 2 * len(groups) * spsa_shots * spsa_steps

    for iteration in range(1, max_iterations + 1):
        if ledger.remaining_search < minimum_candidate_cost:
            termination_reason = "insufficient_budget_for_complete_candidate"
            break
        if method == "B0":
            parent, _ = min(records.values(), key=lambda item: item[1].energy)
            candidate = parent
            operation = "fixed_structure"
        elif method == "B1":
            candidate = Candidate.create(
                random_genome(
                    n_qubits,
                    rng,
                    space=space,
                    initial_depth=(initial_depth[0], initial_depth[1]),
                    max_depth=max_depth,
                    max_cnot=max_cnot,
                ),
                stage="random-search",
            )
            operation = "random_structure"
        elif method == "C1":
            # Only candidates that have already passed through SPSA can act as
            # crossover parents. Early in the run, or when no legal mixed child
            # can be formed, keep the search moving with the M2 mutation path.
            polished = [item for item in population if item.optimization_steps > 0]
            parent_pairs = [
                (first, second)
                for first_index, first in enumerate(polished)
                for second in polished[first_index + 1 :]
                if first.genome.canonical_hash() != second.genome.canonical_hash()
            ]
            if parent_pairs:
                parent, second_parent = parent_pairs[int(rng.integers(len(parent_pairs)))]
                if rng.random() < 0.5:
                    parent, second_parent = second_parent, parent
                try:
                    candidate = crossover(
                        parent,
                        second_parent,
                        rng,
                        max_depth=max_depth,
                        max_cnot=max_cnot,
                        space=space,
                    )
                    operation = "gate_prefix_suffix_crossover"
                except RuntimeError:
                    candidate = mutate(
                        parent,
                        rng,
                        max_depth=max_depth,
                        max_cnot=max_cnot,
                        space=space,
                        inherit_parameters=True,
                    )
                    operation = f"mutation_fallback:{candidate.metadata.get('mutation', 'mutation')}"
            else:
                parent = population[int(rng.integers(len(population)))]
                candidate = mutate(
                    parent,
                    rng,
                    max_depth=max_depth,
                    max_cnot=max_cnot,
                    space=space,
                    inherit_parameters=True,
                )
                operation = f"mutation_warmup:{candidate.metadata.get('mutation', 'mutation')}"
        else:
            parent = population[int(rng.integers(len(population)))]
            candidate = mutate(
                parent,
                rng,
                max_depth=max_depth,
                max_cnot=max_cnot,
                space=space,
                inherit_parameters=method != "A1",
            )
            operation = str(candidate.metadata.get("mutation", "mutation"))

        candidate, spsa_records = optimize_spsa(
            candidate,
            evaluator,
            rng,
            steps=spsa_steps,
            shots_per_group=spsa_shots,
            a=float(search.get("spsa_a", 0.15)),
            c=float(search.get("spsa_c", 0.1)),
        )
        # A zero-parameter circuit legitimately skips SPSA; it remains comparable as
        # a frozen candidate and its historical optimization cost is logged.
        estimate = evaluator.evaluate(
            candidate,
            initial_allocation,
            purpose=f"screen:{candidate.candidate_id}",
            rng=rng,
            use_cache=False,
        )
        emit(
            {
                "type": "candidate_evaluated",
                "stage": "screen",
                "iteration": iteration,
                "candidate_id": candidate.candidate_id,
                "parent_id": candidate.parent_id,
                "secondary_parent_id": candidate.metadata.get("secondary_parent_id"),
                "operation": operation,
                "energy": estimate.energy,
                "lower": estimate.lower,
                "upper": estimate.upper,
                "depth": candidate.genome.depth,
                "cnot_count": candidate.genome.cnot_count,
                "parameter_count": candidate.genome.parameter_count,
                "optimization_steps": len(spsa_records),
                "historical_optimization_steps": candidate.optimization_steps,
                "genome": candidate.genome.to_dict(),
                "shots": estimate.shots,
                "spent": ledger.spent,
            }
        )

        eliminated = False
        decision = "uniform_point_ranking"
        if method in {"M1", "M2", "A1", "C1"} and records:
            incumbent, incumbent_estimate = min(records.values(), key=lambda item: item[1].energy)
            if estimate.lower > incumbent_estimate.upper:
                eliminated = True
                decision = "conservative_elimination"
            elif estimate.upper < incumbent_estimate.lower:
                decision = "conservative_acceptance"
            else:
                decision = "interval_overlap"
                refinement_shots = int(search["refinement_shots_per_group"])
                for round_index in range(1, int(search.get("max_refinement_rounds", 2)) + 1):
                    per_candidate_total = refinement_shots * len(groups)
                    if not ledger.can_reserve(2 * per_candidate_total, "search"):
                        decision = "heuristic_overlap_budget_limited"
                        break
                    child_allocation = allocate_shots(
                        groups,
                        per_candidate_total,
                        stats=estimate.stats,
                        variance_aware=method in {"M2", "A1", "C1"},
                    )
                    incumbent_allocation = allocate_shots(
                        groups,
                        per_candidate_total,
                        stats=incumbent_estimate.stats,
                        variance_aware=method in {"M2", "A1", "C1"},
                    )
                    estimate = evaluator.evaluate(
                        candidate,
                        child_allocation,
                        purpose=f"refine:{candidate.candidate_id}:round{round_index}",
                        rng=rng,
                        stream=estimate,
                        use_cache=False,
                    )
                    incumbent_estimate = evaluator.evaluate(
                        incumbent,
                        incumbent_allocation,
                        purpose=f"refine:{incumbent.candidate_id}:round{round_index}",
                        rng=rng,
                        stream=incumbent_estimate,
                        use_cache=False,
                    )
                    records[incumbent.candidate_id] = (incumbent, incumbent_estimate)
                    emit(
                        {
                            "type": "refinement_decision",
                            "iteration": iteration,
                            "round": round_index,
                            "candidate_id": candidate.candidate_id,
                            "incumbent_id": incumbent.candidate_id,
                            "variance_aware": method in {"M2", "A1", "C1"},
                            "candidate_allocation": child_allocation,
                            "incumbent_allocation": incumbent_allocation,
                            "candidate_interval": [estimate.lower, estimate.upper],
                            "incumbent_interval": [incumbent_estimate.lower, incumbent_estimate.upper],
                            "spent": ledger.spent,
                        }
                    )
                    if estimate.lower > incumbent_estimate.upper:
                        eliminated = True
                        decision = "conservative_elimination_after_refinement"
                        break
                    if estimate.upper < incumbent_estimate.lower:
                        decision = "conservative_acceptance_after_refinement"
                        break
                else:
                    decision = "heuristic_point_ranking_after_overlap"

        if not eliminated:
            old = records.get(candidate.candidate_id)
            if old is None or estimate.energy <= old[1].energy:
                records[candidate.candidate_id] = (candidate, estimate)
            if method != "B0":
                population = select_diverse(
                    [(item[0], item[1].energy) for item in records.values()],
                    min(population_size, len(records)),
                )
                allowed = {item.candidate_id for item in population}
                # Retain estimates only for the active competition population.
                records = {candidate_id: item for candidate_id, item in records.items() if candidate_id in allowed}
        active_incumbent, active_estimate = min(records.values(), key=lambda item: item[1].energy)
        emit(
            {
                "type": "selection_decision",
                "iteration": iteration,
                "candidate_id": candidate.candidate_id,
                "decision": decision,
                "eliminated": eliminated,
                "active_population": len(records),
                "incumbent_id": active_incumbent.candidate_id,
                "incumbent_energy": active_estimate.energy,
                "incumbent_genome": active_incumbent.genome.to_dict(),
                "spent": ledger.spent,
            }
        )
    else:
        termination_reason = "max_iterations"

    selected, search_estimate = min(records.values(), key=lambda item: item[1].energy)
    emit(
        {
            "type": "final_selection_frozen",
            "candidate_id": selected.candidate_id,
            "search_energy": search_estimate.energy,
            "search_interval": [search_estimate.lower, search_estimate.upper],
            "spent": ledger.spent,
        }
    )
    final_allocation = allocate_shots(groups, ledger.remaining_final, variance_aware=False, minimum=1)
    final_estimate = evaluator.evaluate(
        selected,
        final_allocation,
        purpose=f"final_confirmation:{selected.candidate_id}",
        rng=rng,
        phase="final",
        use_cache=False,
    )
    emit(
        {
            "type": "final_confirmation",
            "candidate_id": selected.candidate_id,
            "energy": final_estimate.energy,
            "standard_error": final_estimate.standard_error,
            "hoeffding_radius": final_estimate.hoeffding_radius,
            "allocation": final_allocation,
            "spent": ledger.spent,
        }
    )
    return SearchResult(
        method=method,
        seed=seed,
        selected=selected,
        search_estimate=search_estimate,
        final_estimate=final_estimate,
        ledger=ledger,
        events=tuple(events),
        termination_reason=termination_reason,
        candidates_evaluated=sum(event.get("type") == "candidate_evaluated" for event in events),
    )

