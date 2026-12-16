import math

from beqas.quantum import Hamiltonian, PauliTerm, group_qwc
from beqas.quantum.statistics import GroupStats


def test_qwc_grouping_and_identity_offset():
    hamiltonian = Hamiltonian(
        2,
        (
            PauliTerm(1.0, "ZZ"),
            PauliTerm(0.5, "XI"),
            PauliTerm(0.5, "IX"),
            PauliTerm(2.0, "II"),
        ),
    )
    groups = group_qwc(hamiltonian)
    assert hamiltonian.identity_offset == 2.0
    assert len(groups) == 2
    assert {group.basis for group in groups} == {"ZZ", "XX"}


def test_group_covariance_uses_per_shot_weighted_value():
    hamiltonian = Hamiltonian(2, (PauliTerm(1.0, "ZI"), PauliTerm(1.0, "IZ")))
    group = group_qwc(hamiltonian)[0]
    stats = GroupStats(group.group_id)
    stats.update({"00": 50, "11": 50}, group)
    assert stats.mean == 0.0
    # Y is +2 or -2; its variance is about 4, not the independent-term value 2.
    assert math.isclose(stats.sample_variance, 400 / 99, rel_tol=1e-12)

