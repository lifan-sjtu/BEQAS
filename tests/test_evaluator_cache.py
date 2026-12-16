import numpy as np

from beqas.budget import BudgetLedger
from beqas.circuits import Candidate, GateSpec, Genome
from beqas.quantum import Evaluator, Hamiltonian, PauliTerm, group_qwc


class FakeBackend:
    backend_id = "fake-v1"
    noise_id = "ideal"

    def __init__(self):
        self.calls = 0

    def sample(self, genome, basis, shots, rng):
        self.calls += 1
        return {"0" * genome.n_qubits: shots}


def test_cache_parameter_isolation_and_final_bypass():
    hamiltonian = Hamiltonian(1, (PauliTerm(1.0, "Z"),))
    groups = group_qwc(hamiltonian)
    backend = FakeBackend()
    ledger = BudgetLedger(100, 20)
    evaluator = Evaluator(hamiltonian, groups, backend, ledger)
    candidate = Candidate.create(Genome(1, (GateSpec.rotation("ry", 0, 0.0),)))
    first = evaluator.evaluate(candidate, {"g0": 5}, purpose="first", rng=np.random.default_rng(1))
    assert evaluator.new_stream(candidate) is first
    changed = candidate.with_theta([0.2])
    assert evaluator.new_stream(changed).stream_id != first.stream_id
    final = evaluator.evaluate(
        candidate,
        {"g0": 5},
        purpose="final",
        rng=np.random.default_rng(1),
        phase="final",
        use_cache=False,
    )
    assert final.stream_id != first.stream_id
    assert backend.calls == 2

