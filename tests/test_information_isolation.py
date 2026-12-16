from pathlib import Path


def test_search_does_not_import_exact_evaluator():
    search_root = Path("src/beqas/search")
    source = "\n".join(path.read_text(encoding="utf-8") for path in search_root.glob("*.py"))
    assert "analysis.exact" not in source
    assert "exact_circuit_energy" not in source

