import numpy as np

from beqas.circuits import Candidate, GateSpec, Genome
from beqas.evolution import mutate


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

