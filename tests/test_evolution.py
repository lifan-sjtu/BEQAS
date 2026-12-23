import numpy as np

from beqas.circuits import Candidate, GateSpec, Genome
from beqas.evolution import mutate, select_parent


def test_insert_preserves_existing_ids_and_parameters():
    genome = Genome(
        2,
        (
            GateSpec.rotation("ry", 0, 0.3),
            GateSpec.cnot(0, 1),
        ),
    )
    parent = Candidate.create(genome)
    child = mutate(
        parent,
        np.random.default_rng(2),
        max_depth=8,
        max_cnot=4,
        probabilities=[1, 0, 0, 0, 0, 0],
    )
    child_by_id = {gate.gate_id: gate for gate in child.genome.gates}
    for gate in parent.genome.gates:
        assert child_by_id[gate.gate_id] == gate


def test_no_inheritance_resets_rotation_but_keeps_legal_genome():
    parent = Candidate.create(Genome(2, (GateSpec.rotation("ry", 0, 1.234),)))
    child = mutate(
        parent,
        np.random.default_rng(3),
        max_depth=8,
        max_cnot=4,
        inherit_parameters=False,
        probabilities=[1, 0, 0, 0, 0, 0],
    )
    child.genome.validate(max_depth=8, max_cnot=4)
    assert 1.234 not in child.theta


def test_move_gate_reorders_without_rewriting_gates():
    genome = Genome(
        2,
        (
            GateSpec.rotation("ry", 0, 0.3),
            GateSpec.cnot(0, 1),
            GateSpec.rotation("rz", 1, 0.7),
        ),
    )
    parent = Candidate.create(genome)
    child = mutate(
        parent,
        np.random.default_rng(0),
        max_depth=8,
        max_cnot=4,
        probabilities=[0, 0, 0, 0, 0, 1],
    )
    assert child.metadata["mutation"] == "move_gate"
    assert [gate.gate_id for gate in child.genome.gates] != [
        gate.gate_id for gate in parent.genome.gates
    ]
    assert {gate.gate_id: gate for gate in child.genome.gates} == {
        gate.gate_id: gate for gate in parent.genome.gates
    }
    child.genome.validate(max_depth=8, max_cnot=4)


def test_inserted_rotation_starts_at_identity():
    parent = Candidate.create(Genome(2, (GateSpec.cnot(0, 1),)))
    child = mutate(
        parent,
        np.random.default_rng(1),
        max_depth=8,
        max_cnot=4,
        probabilities=[1, 0, 0, 0, 0, 0],
    )
    inserted = [gate for gate in child.genome.gates if gate.gate_id not in {
        gate.gate_id for gate in parent.genome.gates
    }]
    assert len(inserted) == 1
    assert inserted[0].is_parametric
    assert inserted[0].parameter == 0.0


def test_child_inherits_optimization_step_count():
    parent = Candidate.create(
        Genome(2, (GateSpec.rotation("ry", 0, 0.3),)),
    )
    parent = Candidate.from_dict({**parent.to_dict(), "optimization_steps": 7})
    child = mutate(
        parent,
        np.random.default_rng(2),
        max_depth=8,
        max_cnot=4,
        probabilities=[1, 0, 0, 0, 0, 0],
    )
    assert child.optimization_steps == 7
    reset = mutate(
        parent,
        np.random.default_rng(2),
        max_depth=8,
        max_cnot=4,
        inherit_parameters=False,
        probabilities=[1, 0, 0, 0, 0, 0],
    )
    assert reset.optimization_steps == 0


def test_tournament_parent_prefers_lower_sampled_energy():
    candidates = [
        Candidate.create(Genome(1, (GateSpec.rotation("ry", 0, 0.1 * index),)))
        for index in range(3)
    ]
    scored = [(candidates[0], 3.0), (candidates[1], 1.0), (candidates[2], 2.0)]
    for seed in range(5):
        selected = select_parent(scored, np.random.default_rng(seed), tournament_size=3)
        assert selected is candidates[1]

