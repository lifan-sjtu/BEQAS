import pytest

from beqas.budget import BudgetExceeded, BudgetLedger


def test_search_boundary_and_idempotent_commit():
    ledger = BudgetLedger(100, 10)
    assert ledger.reserve("a", 89, phase="search", purpose="test")
    with pytest.raises(BudgetExceeded):
        ledger.reserve("too-much", 2, phase="search", purpose="test")
    assert ledger.reserve("last", 1, phase="search", purpose="test")
    assert ledger.commit("a", 89) == 89
    assert ledger.commit("a", 89) == 89
    assert ledger.commit("last", 1) == 1
    assert ledger.spent_search == 90
    assert ledger.remaining_search == 0


def test_cancel_and_unknown_consumption():
    ledger = BudgetLedger(50, 10)
    ledger.reserve("cancel", 5, phase="search", purpose="known-not-run")
    assert ledger.cancel("cancel")
    assert ledger.spent == 0
    ledger.reserve("unknown", 7, phase="search", purpose="backend-error")
    assert ledger.commit("unknown", None) == 7
    assert ledger.spent == 7
    ledger.reserve("final", 10, phase="final", purpose="confirmation")
    ledger.commit("final", 10)
    assert ledger.spent_final == 10

