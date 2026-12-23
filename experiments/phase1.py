"""Phase-1 experiment CLI and artifact writer.

Examples
--------
    python -m experiments.phase1 TASK RESOURCES OUTPUT \
        --methods M0,M1,M2,M3,M4 --seeds 42 --budget 100000

Every run directory contains the circuit, final parameters, shot/energy,
gradient, architecture and policy histories, budget usage and an offline
validation report.  Exact state-vector diagnostics are computed only after the
final circuit is frozen; the online search receives sampled counts only.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from collections import Counter
from importlib import metadata as package_metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from beqas.analysis.exact import hamiltonian_matrix
from beqas.circuits.operator_pool import (
    as_qasm,
    count_resources,
    gate_angle,
    gate_wires,
    legal_circuit,
    lower_gates,
)
from beqas.search.phase1 import run_phase1
from experiments.objectives import SampledObjective
from experiments.tasks import configuration, pack


def _jsonable(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf8",
    )


def _csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_jsonable(value), ensure_ascii=False, separators=(",", ":"))
    return value


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unavailable"


def _versions() -> dict:
    packages = {
        name: package_metadata.version(name)
        for name in ("deepquantum", "numpy", "torch", "scipy", "pytest")
        if _has_version(name)
    }
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "git_head": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--short"),
    }


def _has_version(name: str) -> bool:
    try:
        package_metadata.version(name)
        return True
    except package_metadata.PackageNotFoundError:
        return False


def _exact_metrics(objective: SampledObjective) -> dict:
    """Offline exact reference for a frozen final circuit."""
    if objective.kind == "hamiltonian":
        matrix = hamiltonian_matrix(objective.hamiltonian)
        eigenvalues = np.linalg.eigvalsh(matrix)
        emin = float(eigenvalues[0] + objective.raw_offset)
        emax = float(eigenvalues[-1] + objective.raw_offset)
        optimum = emin if objective.direction == "min" else emax
        return {
            "optimum": optimum,
            "range": [emin, emax],
            "span": max(0.0, emax - emin),
        }
    if objective.kind == "diagonal_ising":
        return {"optimum": None, "range": None, "span": None}
    return {"optimum": None, "range": None, "span": None}


def _energy_history(result: dict, objective: SampledObjective) -> list[dict]:
    rows = []
    for entry in result.get("meter_log", []):
        if "loss" not in entry:
            continue
        loss = float(entry["loss"])
        value = -loss * objective.sign
        rows.append(
            {
                "spent": int(result["budget"] - int(entry["remaining"])),
                "remaining": int(entry["remaining"]),
                "purpose": entry["purpose"],
                "uid": int(entry["uid"]),
                "shots": int(entry["shots"]),
                "energy": value,
                "se": float(entry.get("se", 0.0)),
                "two_shots": int(entry.get("two_shots", 0)),
            }
        )
    return rows


def _budget_usage(result: dict) -> dict:
    by_purpose = Counter()
    for entry in result.get("meter_log", []):
        by_purpose[entry["purpose"]] += int(entry["shots"])
    budget = int(result["budget"])
    return {
        "budget": budget,
        "spent": int(result["spent"]),
        "spent_search": int(result["spent_search"]),
        "spent_final": int(result["final"]),
        "remaining": budget - int(result["spent"]),
        "final_reserve": budget // 10,
        "by_purpose": dict(sorted(by_purpose.items())),
        "entries": result.get("meter_log", []),
    }


def _native_qasm(result: dict, cfg: dict) -> tuple[str, list]:
    native = tuple(cfg["gates"])
    gates = tuple(tuple(g) for g in result["gates"])
    lowered = lower_gates(gates, native=native)
    return as_qasm(lowered, int(cfg["n"])), lowered


def _parameter_file(result: dict, cfg: dict, lowered: tuple) -> dict:
    compact = []
    for gate_id, gate in zip(result["ids"], result["gates"]):
        compact.append(
            {
                "id": gate_id,
                "gate": gate[0],
                "wires": list(gate_wires(gate)),
                "theta": gate_angle(gate),
            }
        )
    native = []
    for gate in lowered:
        native.append(
            {
                "gate": gate[0],
                "wires": list(gate_wires(gate)),
                "theta": gate_angle(gate),
            }
        )
    return {
        "method": result["method"],
        "seed": int(result["seed"]),
        "gate_parameters": result["parameters"],
        "compact_gates": compact,
        "native_gates": native,
    }


def _run_artifacts(output: Path, task: dict, resources: dict, cfg: dict, result: dict) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    qasm, lowered = _native_qasm(result, cfg)
    (output / "best_circuit.qasm").write_text(qasm + "\n", encoding="utf8")
    _write_json(output / "parameters.json", _parameter_file(result, cfg, lowered))
    _write_json(output / "budget_usage.json", _budget_usage(result))
    _write_json(
        output / "validation_report.json",
        {
            "method": result["method"],
            "seed": int(result["seed"]),
            "budget": int(result["budget"]),
            "constraints": {
                "n": int(cfg["n"]),
                "depth": int(cfg["depth"]),
                "two_qubit": int(cfg["limit"]),
                "gates": list(cfg["gates"]),
                "edges": [list(e) for e in cfg["edges"]],
                "initial": cfg["initial"],
            },
            "final": {
                "value": float(result["value"]),
                "se": float(result["se"]),
                "interval_95": [
                    float(result["value"] - 1.96 * result["se"]),
                    float(result["value"] + 1.96 * result["se"]),
                ],
                "spent": int(result["spent"]),
                "final_shots": int(result["final"]),
                "depth": int(result["depth"]),
                "two": int(result["two"]),
                "lowered_depth": int(result["lowered_depth"]),
                "lowered_two": int(result["lowered_two"]),
                "legal": bool(
                    legal_circuit(
                        tuple(tuple(g) for g in result["gates"]),
                        cfg,
                    )
                ),
                "steps": int(result["steps"]),
                "gates": result["gates"],
                "ids": result["ids"],
            },
            "diagnostics": result["diagnostics"],
            "final_counts": result["final_counts"],
            "versions": _versions(),
            "seconds": float(result["seconds"]),
        },
    )
    _write_csv(output / "energy_history.csv", _energy_history(result, SampledObjective(task)))
    _write_csv(output / "gradient_history.csv", result.get("gradient_history", []))
    architecture_lines = [
        json.dumps(_jsonable(row), ensure_ascii=False, allow_nan=False)
        for row in result.get("architecture_history", [])
    ]
    (output / "architecture_history.jsonl").write_text(
        "\n".join(architecture_lines) + ("\n" if architecture_lines else ""),
        encoding="utf8",
    )
    _write_csv(output / "policy_history.csv", result.get("policy_history", []))
    _write_json(output / "task.json", task)
    _write_json(output / "resources.json", resources)
    _write_json(output / "result.json", result)
    return {
        "method": result["method"],
        "seed": int(result["seed"]),
        "value": float(result["value"]),
        "se": float(result["se"]),
        "spent": int(result["spent"]),
        "final": int(result["final"]),
        "depth": int(result["depth"]),
        "two": int(result["two"]),
        "steps": int(result["steps"]),
        "ideal": result["diagnostics"].get("ideal"),
        "optimum": result["diagnostics"].get("optimum"),
        "distance": result["diagnostics"].get("distance"),
        "seconds": float(result["seconds"]),
    }


def _summary_row(result: dict, objective: SampledObjective, exact: dict) -> dict:
    diagnostics = result["diagnostics"]
    normalized = None
    distance = diagnostics.get("distance")
    ideal = diagnostics.get("ideal")
    if objective.kind == "hamiltonian" and ideal is not None:
        span = exact.get("span")
        if span and span > 0:
            normalized = abs(float(distance or 0.0)) / span
    elif objective.kind in ("state", "distribution") and ideal is not None:
        normalized = max(0.0, 1.0 - float(ideal))
    return {
        "method": result["method"],
        "seed": int(result["seed"]),
        "value": float(result["value"]),
        "se": float(result["se"]),
        "search_loss": float(result["search_loss"]),
        "exact_ideal": ideal,
        "exact_optimum": diagnostics.get("optimum", exact.get("optimum")),
        "exact_distance": distance,
        "normalized_error": normalized,
        "depth": int(result["depth"]),
        "two": int(result["two"]),
        "lowered_depth": int(result.get("lowered_depth", result["depth"])),
        "lowered_two": int(result.get("lowered_two", result["two"])),
        "steps": int(result["steps"]),
        "spent": int(result["spent"]),
        "final": int(result["final"]),
        "seconds": float(result["seconds"]),
    }


def execute(task: dict, resources: dict, output: Path, args) -> list[dict]:
    if "version" not in task:
        task = pack(task)
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    seeds = args.seeds if args.seeds is not None else [int(resources["seed"])]
    rows = []
    for method in methods:
        for seed in seeds:
            run_resources = dict(resources, seed=int(seed))
            if args.budget is not None:
                run_resources["budget"] = int(args.budget)
            cfg = configuration(task, run_resources)
            objective = SampledObjective(task)
            cfg["batch"] = int(args.batch)
            result = run_phase1(
                objective,
                cfg,
                method=method,
                batch=int(args.batch),
                local_steps=int(args.local_steps),
                initial_steps=int(args.initial_steps),
                max_actions=int(args.max_actions),
                max_iterations=int(args.max_iterations),
                patience=int(args.patience),
                min_improvement=float(args.min_improvement),
                min_snr=float(args.min_snr),
            )
            run_dir = output / f"{method}-s{seed}"
            _run_artifacts(run_dir, task, run_resources, cfg, result)
            exact = _exact_metrics(objective)
            rows.append(_summary_row(result, objective, exact))
    _write_csv(
        output / "baseline_comparison.csv",
        rows,
        fields=[
            "method", "seed", "value", "se", "search_loss", "exact_ideal",
            "exact_optimum", "exact_distance", "normalized_error", "depth",
            "two", "lowered_depth", "lowered_two", "steps", "spent", "final",
            "seconds",
        ],
    )
    _write_json(output / "baseline_comparison.json", rows)
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the phase-1 self-evolving solver.")
    parser.add_argument("task", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--methods", default="M2")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--local-steps", type=int, default=1)
    parser.add_argument("--initial-steps", type=int, default=1)
    parser.add_argument("--max-actions", type=int, default=120)
    parser.add_argument("--max-iterations", type=int, default=100000)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--min-snr", type=float, default=0.5)
    return parser


if __name__ == "__main__":
    args = _parser().parse_args()
    task_spec = json.loads(args.task.read_bytes())
    resource_spec = json.loads(args.resources.read_bytes())
    started = perf_counter()
    rows = execute(task_spec, resource_spec, args.output, args)
    print(
        {
            "runs": len(rows),
            "output": str(args.output),
            "seconds": round(perf_counter() - started, 3),
            "summary": rows,
        }
    )
