from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from beqas.circuits import Candidate, GateSpec, Genome, ValidationError


MUTATION_OPERATORS = (
    "insert_rotation",
    "delete_gate",
    "replace_gate",
    "insert_cnot",
    "delete_cnot",
    "move_gate",
)


def random_genome(
    n_qubits: int,
    rng: np.random.Generator,
    *,
    initial_depth: tuple[int, int],
    max_depth: int,
    max_cnot: int,
    space=None,
) -> Genome:
    target_depth = int(rng.integers(initial_depth[0], initial_depth[1] + 1))
    gates: list[GateSpec] = []
    for _ in range(target_depth):
        for qubit in rng.permutation(n_qubits):
            if rng.random() < 0.65:
                gate_type = "ry" if rng.random() < 0.5 else "rz"
                gates.append(GateSpec.rotation(gate_type, int(qubit), float(rng.normal(0, 0.25))))
        if n_qubits > 1 and rng.random() < 0.55:
            left = int(rng.integers(0, n_qubits - 1))
            control, target = (left, left + 1) if rng.random() < 0.5 else (left + 1, left)
            gates.append(GateSpec.cnot(control, target))
    genome = restrict(Genome(n_qubits, tuple(gates)), space, rng, set())
    # Random construction can overshoot logical depth; take the longest legal prefix.
    while genome.gates:
        try:
            genome.validate(max_depth=max_depth, max_cnot=max_cnot, adjacent_only=not space)
            break
        except ValidationError:
            genome = Genome(n_qubits, genome.gates[:-1])
    return genome


def fixed_ansatz(n_qubits: int, *, layers: int, max_depth: int, max_cnot: int) -> Genome:
    gates: list[GateSpec] = []
    for _ in range(layers):
        gates.extend(GateSpec.rotation("ry", q, 0.0) for q in range(n_qubits))
        for q in range(n_qubits - 1):
            gates.append(GateSpec.cnot(q, q + 1))
        gates.extend(GateSpec.rotation("rz", q, 0.0) for q in range(n_qubits))
    genome = Genome(n_qubits, tuple(gates))
    genome.validate(max_depth=max_depth, max_cnot=max_cnot)
    return genome


def initialize_population(
    size: int,
    n_qubits: int,
    rng: np.random.Generator,
    *,
    initial_depth: tuple[int, int],
    max_depth: int,
    max_cnot: int,
    space=None,
) -> list[Candidate]:
    if size < 1:
        raise ValueError("population size must be positive")
    population = [Candidate.create(Genome(n_qubits), stage="initial-reference")]
    while len(population) < size:
        population.append(
            Candidate.create(
                random_genome(
                    n_qubits,
                    rng,
                    initial_depth=initial_depth,
                    max_depth=max_depth,
                    max_cnot=max_cnot, space=space,
                ),
                stage="initial-random",
            )
        )
    return population


def _random_cnot(n_qubits: int, rng: np.random.Generator) -> GateSpec:
    left = int(rng.integers(0, n_qubits - 1))
    return GateSpec.cnot(left, left + 1) if rng.random() < 0.5 else GateSpec.cnot(left + 1, left)


def _random_rotation_type(rng: np.random.Generator, space=None) -> str:
    if space and not space.get("rz", True):
        return "ry"
    return "ry" if rng.random() < 0.5 else "rz"


def _apply_mutation(genome: Genome, operation: str, rng: np.random.Generator, *, space=None) -> Genome:
    gates = list(genome.gates)
    if operation == "insert_rotation":
        position = int(rng.integers(0, len(gates) + 1))
        gate_type = _random_rotation_type(rng, space)
        # New rotations start at the identity so a structural edit is a
        # true "grow from identity" step rather than a random restart.
        gate = GateSpec.rotation(gate_type, int(rng.integers(genome.n_qubits)), 0.0)
        gates.insert(position, gate)
    elif operation == "delete_gate":
        if not gates:
            raise ValueError("no gate to delete")
        gates.pop(int(rng.integers(len(gates))))
    elif operation == "replace_gate":
        if not gates:
            raise ValueError("no gate to replace")
        index = int(rng.integers(len(gates)))
        if genome.n_qubits > 1 and rng.random() < 0.3:
            gates[index] = _random_cnot(genome.n_qubits, rng)
        else:
            gate_type = _random_rotation_type(rng, space)
            gates[index] = GateSpec.rotation(
                gate_type, int(rng.integers(genome.n_qubits)), 0.0
            )
    elif operation == "insert_cnot":
        if genome.n_qubits < 2:
            raise ValueError("CNOT needs at least two qubits")
        gates.insert(int(rng.integers(0, len(gates) + 1)), _random_cnot(genome.n_qubits, rng))
    elif operation == "delete_cnot":
        indices = [index for index, gate in enumerate(gates) if gate.type == "cnot"]
        if not indices:
            raise ValueError("no CNOT to delete")
        gates.pop(int(rng.choice(indices)))
    elif operation == "move_gate":
        if len(gates) < 2:
            raise ValueError("need at least two gates to reorder")
        source = int(rng.integers(len(gates)))
        destination = int(rng.integers(len(gates) - 1))
        if destination >= source:
            destination += 1
        gate = gates.pop(source)
        gates.insert(destination, gate)
    else:
        raise ValueError(f"unknown mutation operation: {operation}")
    return Genome(genome.n_qubits, tuple(gates))


def mutate(
    parent: Candidate,
    rng: np.random.Generator,
    *,
    max_depth: int,
    max_cnot: int,
    space=None,
    inherit_parameters: bool = True,
    probabilities: Sequence[float] | None = None,
) -> Candidate:
    probabilities = probabilities or [1 / len(MUTATION_OPERATORS)] * len(MUTATION_OPERATORS)
    probabilities_array = np.asarray(probabilities, dtype=float)
    probabilities_array /= probabilities_array.sum()
    for _ in range(64):
        operation = str(rng.choice(MUTATION_OPERATORS, p=probabilities_array))
        try:
            genome = _apply_mutation(parent.genome, operation, rng, space=space)
            genome = restrict(genome, space, rng, {g.gate_id for g in parent.genome.gates})
            if genome == parent.genome:
                continue
            genome.validate(max_depth=max_depth, max_cnot=max_cnot, adjacent_only=not space)
        except (ValueError, ValidationError):
            continue
        if not inherit_parameters:
            reset = [
                replace(gate, parameter=float(rng.normal(0, 0.1))) if gate.is_parametric else gate
                for gate in genome.gates
            ]
            genome = Genome(genome.n_qubits, tuple(reset))
        return parent.child(
            genome,
            metadata={"mutation": operation, "parameter_inheritance": inherit_parameters},
            inherit_optimization_steps=inherit_parameters,
        )
    raise RuntimeError("could not produce a legal mutation after 64 attempts")


def select_parent(
    scored: Sequence[tuple[Candidate, float]],
    rng: np.random.Generator,
    tournament_size: int = 2,
) -> Candidate:
    """Choose a parent by fitness tournament over the active population.

    ``tournament_size=1`` is uniform random selection and is kept for the
    legacy ablation; larger tournaments bias selection toward lower sampled
    energy while retaining exploration.
    """
    if not scored:
        raise ValueError("cannot select a parent from an empty population")
    size = max(1, min(int(tournament_size), len(scored)))
    indices = rng.choice(len(scored), size=size, replace=False)
    return min(
        (scored[int(index)] for index in indices),
        key=lambda item: (item[1], item[0].genome.depth, item[0].candidate_id),
    )[0]


def select_diverse(
    scored: Sequence[tuple[Candidate, float]],
    size: int,
) -> list[Candidate]:
    """Keep energy elites while preferring a distinct structure hash on ties."""
    ordered = sorted(scored, key=lambda item: (item[1], item[0].genome.depth))
    selected: list[Candidate] = []
    seen: set[str] = set()
    for candidate, _ in ordered:
        structure = candidate.genome.canonical_hash()
        if structure not in seen:
            selected.append(candidate)
            seen.add(structure)
            if len(selected) == size:
                return selected
    for candidate, _ in ordered:
        if candidate not in selected:
            selected.append(candidate)
            if len(selected) == size:
                break
    return selected


def restrict(genome, space, rng, inherited):
    if not space:
        return genome
    gates = []
    for gate in genome.gates:
        if gate.gate_id not in inherited:
            if gate.type == "cnot":
                if not space.get("edges"):
                    continue
                edges = space["edges"]
                gate = replace(gate, qubits=tuple(edges[int(rng.integers(len(edges)))]))
            elif not space.get("rz", True):
                gate = replace(gate, type="ry")
        gates.append(gate)
    return Genome(genome.n_qubits, tuple(gates))

