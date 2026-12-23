from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_METHODS = {"B0", "B1", "B2", "M1", "M2", "A1"}


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    task = config.get("task", {})
    search = config.get("search", {})
    from beqas.quantum.hamiltonian import from_task
    from_task(task)
    if int(task.get("n_qubits", 0)) < 2:
        raise ValueError("Ising task needs at least two qubits")
    method = str(search.get("method", "M1")).upper()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported method: {method}")
    budget = int(search.get("budget", 0))
    final_fraction = float(search.get("final_fraction", 0.1))
    if budget <= 0 or not 0 < final_fraction < 1:
        raise ValueError("require a positive budget and 0 < final_fraction < 1")
    for key in ("initial_shots_per_group", "refinement_shots_per_group", "spsa_shots_per_group"):
        if int(search.get(key, 0)) <= 0:
            raise ValueError(f"{key} must be positive")
    selection = str(search.get("parent_selection", "tournament")).lower()
    if selection not in {"uniform", "tournament"}:
        raise ValueError(f"unsupported parent_selection: {selection}")
    if int(search.get("parent_tournament_size", 2)) <= 0:
        raise ValueError("parent_tournament_size must be positive")
    if float(search.get("spsa_min_snr", 0.0)) < 0:
        raise ValueError("spsa_min_snr must be non-negative")


def with_overrides(
    config: dict[str, Any],
    *,
    method: str | None = None,
    budget: int | None = None,
) -> dict[str, Any]:
    result = deepcopy(config)
    if method is not None:
        result.setdefault("search", {})["method"] = method.upper()
    if budget is not None:
        result.setdefault("search", {})["budget"] = int(budget)
    validate_config(result)
    return result

