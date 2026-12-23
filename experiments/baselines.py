"""Matched-budget baselines for BEQAS sampled tasks.

Every method receives the same task, resource constraints, seed and total shot
budget.  The exact state vector is used only after a method has frozen its
final circuit, to report an offline quality reference; it is never available
to the search algorithms.

Examples
--------
    python -m experiments.baselines TASK RESOURCES OUTPUT \
        --methods fixed_hea,random,evolution,m2,dqas \
        --seeds 0 1 2 --budget 30000

The output directory receives ``runs.csv``, ``summary.csv``,
``summary.json`` and per-run JSON files under ``runs/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
from importlib import metadata as package_metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from beqas.analysis.exact import hamiltonian_matrix
from beqas.learning.dqas import run_dqas
from beqas.search.unified import search
from experiments.joint import run as joint_run
from experiments.objectives import SampledObjective
from experiments.synthesis import resources as count_resources
from experiments.synthesis import simulate
from experiments.tasks import configuration, pack


METHODS = ("fixed_hea", "random", "evolution", "m2", "dqas")
_SUMMARY_FIELDS = (
    "energy",
    "error",
    "fidelity",
    "tv",
    "se",
    "depth",
    "two",
    "spent",
    "seconds",
)


def _hea_ansatz(objective: SampledObjective, cfg: dict, layers: int = 4) -> tuple:
    """Build a legal hardware-efficient Ry/Rz + CX (or allowed analogue) ansatz.

    The rotation angles are seeded by the run seed and are the same for the
    fixed, random-edit and evolutionary baselines.  M2 and DQAS start from
    their own search spaces, so this is a deliberately strong fixed baseline
    rather than a shared initialization for every method.
    """
    if layers < 1:
        raise ValueError("hea layers must be positive")
    n = int(cfg["n"])
    allowed = list(cfg["gates"])
    edges = [tuple(edge) for edge in cfg["edges"]]
    rotations = [name for name in ("ry", "rz") if name in allowed]
    if not rotations:
        rotations = [name for name in ("rx",) if name in allowed]
    if not rotations:
        raise ValueError("fixed HEA requires at least one rotation gate (ry, rz or rx)")
    entangler = next((name for name in ("cx", "cz", "swap") if name in allowed), None)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for a, b in edges:
        key = tuple(sorted((int(a), int(b))))
        if key in seen or a == b:
            continue
        seen.add(key)
        pairs.append((int(a), int(b)))

    rng = np.random.default_rng([int(cfg["seed"]), 7001])
    for size in range(int(layers), 0, -1):
        gates: list[tuple] = []
        for _ in range(size):
            for name in rotations:
                for q in range(n):
                    gates.append((name, q, float(rng.uniform(0.0, 2.0 * math.pi))))
            if entangler is not None:
                for a, b in pairs:
                    gates.append((entangler, a, b))
        depth, two = count_resources(gates, n)
        if depth <= int(cfg["depth"]) and two <= int(cfg["limit"]):
            return tuple(gates)
    raise ValueError("fixed HEA does not fit the depth/two-qubit limits")


def _standard_error(objective: SampledObjective, counts: dict, score: float) -> float:
    total = sum(sum(int(v) for v in group.values()) for group in counts.values())
    if total <= 0:
        return math.inf
    if objective.kind == "state":
        return math.sqrt(max(0.0, score * (1.0 - score)) / total)
    if objective.kind == "distribution":
        return objective.radius(objective.groups[0], total, 0.05)
    _, stats = objective.summarize(counts)
    return math.sqrt(
        sum(
            stat.sample_variance / stat.shots
            for stat in stats.values()
            if stat.shots > 0
        )
    )


def _exact_metric(objective: SampledObjective, circuit: tuple) -> dict:
    """Offline diagnostic; only called after the method has produced a final circuit."""
    vector = simulate(objective.n, objective.initial, circuit)
    if objective.kind in ("hamiltonian", "diagonal_ising"):
        matrix = hamiltonian_matrix(objective.hamiltonian)
        raw = float(np.real(np.vdot(vector, matrix @ vector))) + objective.raw_offset
        eigenvalues = np.linalg.eigvalsh(matrix) + objective.raw_offset
        low, high = float(eigenvalues[0]), float(eigenvalues[-1])
        if objective.direction == "min":
            optimum = low
            numerator = raw - optimum
        else:
            optimum = high
            numerator = optimum - raw
        span = high - low
        error = 0.0 if span <= 1e-15 else max(0.0, numerator / span)
        return {
            "metric": "normalized_energy_error",
            "error": float(error),
            "energy": raw,
            "optimum": float(optimum),
            "energy_gap": float(raw - optimum),
            "energy_span": float(span),
        }
    if objective.kind == "state":
        fidelity = min(1.0, float(abs(np.vdot(objective.target, vector)) ** 2))
        return {
            "metric": "infidelity",
            "error": float(1.0 - fidelity),
            "fidelity": fidelity,
        }
    if objective.kind == "distribution":
        probabilities = np.abs(vector) ** 2
        overlap = float(np.minimum(probabilities, objective.target).sum())
        tv = max(0.0, 1.0 - overlap)
        return {
            "metric": "tv_distance",
            "error": tv,
            "tv": tv,
            "overlap": overlap,
        }
    raise ValueError(f"unsupported objective kind: {objective.kind}")


def run_one(
    task: dict,
    settings: dict,
    method: str,
    *,
    objective: SampledObjective | None = None,
    batch: int = 200,
    hea_layers: int = 4,
    dqas_layers: int = 4,
    dqas_inner_steps: int = 1,
) -> tuple[dict, dict]:
    """Run one method and return ``(record, detail)``.

    Every method receives the same configured shot budget and holds out the
    final 10% for independent confirmation.  A method may leave a small
    unspent remainder (for example, M2's per-group allocation floor); the
    actual amount is recorded and never exceeds the budget.
    """
    if method not in METHODS:
        raise ValueError(f"unknown baseline method: {method}")
    if batch < 1:
        raise ValueError("batch must be positive")
    cfg = configuration(task, settings)
    obj = objective if objective is not None else SampledObjective(task)
    # ``space`` installs the input state used by the offline diagnostic.
    obj.space(cfg)
    started = perf_counter()

    if method in ("fixed_hea", "random", "evolution"):
        initial = _hea_ansatz(obj, cfg, layers=hea_layers)
        joint_method = "fixed" if method == "fixed_hea" else method
        result = joint_run(
            task,
            settings,
            method=joint_method,
            optimizer="spsa",
            batch=batch,
            objective=obj,
            initial=initial,
        )
        candidate = result["candidate"]["circuit"]
        gates = tuple(tuple(gate) for gate in candidate)
        loss = float(result["loss"])
        se = float(result["se"])
        spent = int(result["spent"])
        final_reserve = int(result["final"])
        detail = {
            "trace": result.get("trace", []),
            "history_count": len(result.get("history", [])),
            "probe_shots": result.get("probe_shots", 0),
        }
    elif method == "m2":
        final, ledger, trace, events = search(obj, cfg, *obj.space(cfg))
        gates = tuple(final.circuit)
        loss = -float(final.score)
        se = _standard_error(obj, final.counts, float(final.score))
        spent = int(ledger.spent)
        final_reserve = int(ledger.spent_final)
        detail = {
            "trace": trace,
            "event_count": len(events),
            "final_radius": float(final.radius),
        }
    else:  # dqas
        result = run_dqas(
            obj,
            cfg,
            layers=dqas_layers,
            batch=batch,
            inner_steps=dqas_inner_steps,
            seed=int(cfg["seed"]),
        )
        candidate = result["candidate"]["circuit"]
        gates = tuple(tuple(gate) for gate in candidate)
        loss = float(result["loss"])
        se = float(result["se"])
        spent = int(result["spent"])
        final_reserve = int(result["final"])
        detail = {
            "trace": result.get("trace", []),
            "policy": result.get("policy", {}),
            "history_count": len(result.get("history", [])),
            "best_search_loss": float(result.get("best_search_loss", float("nan"))),
        }

    seconds = perf_counter() - started
    depth, two = count_resources(gates, obj.n)
    metric = _exact_metric(obj, gates)
    value = -loss * obj.sign
    record = {
        "method": method,
        "seed": int(cfg["seed"]),
        "task_kind": obj.kind,
        "budget": int(cfg["budget"]),
        "spent": spent,
        "final_reserve": final_reserve,
        "search_shots": spent - final_reserve,
        "depth": int(depth),
        "two": int(two),
        "measured_value": float(value),
        "se": float(se),
        "loss": loss,
        "seconds": float(seconds),
        "gates": [list(gate) for gate in gates],
        **metric,
    }
    return record, detail


def summarize(records: list[dict]) -> list[dict]:
    """Aggregate per-run records by method (mean/median/quartiles/success)."""
    methods = []
    for record in records:
        if record["method"] not in methods:
            methods.append(record["method"])
    rows: list[dict] = []
    for method in methods:
        group = [record for record in records if record["method"] == method]
        row: dict = {"method": method, "runs": len(group)}
        for field in _SUMMARY_FIELDS:
            values = [
                float(record[field])
                for record in group
                if record.get(field) is not None
                and not math.isnan(float(record[field]))
            ]
            if not values:
                continue
            row[f"{field}_mean"] = statistics.fmean(values)
            row[f"{field}_median"] = statistics.median(values)
            if len(values) > 1:
                q1, q3 = np.percentile(values, [25, 75], method="linear")
                row[f"{field}_q1"] = float(q1)
                row[f"{field}_q3"] = float(q3)
        errors = [float(record["error"]) for record in group]
        row["success_1pct"] = sum(error <= 0.01 for error in errors) / len(errors)
        row["success_5pct"] = sum(error <= 0.05 for error in errors) / len(errors)
        rows.append(row)
    return rows


def _environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        env["deepquantum"] = package_metadata.version("deepquantum")
    except package_metadata.PackageNotFoundError:
        env["deepquantum"] = None
    try:
        env["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        env["git_head"] = None
    return env


def _hash_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False),
        encoding="utf-8",
    )


def _csv_row(record: dict) -> dict:
    return {
        key: record[key]
        for key in (
            "method",
            "seed",
            "task_kind",
            "budget",
            "spent",
            "final_reserve",
            "search_shots",
            "depth",
            "two",
            "measured_value",
            "se",
            "metric",
            "error",
            "energy",
            "optimum",
            "energy_gap",
            "fidelity",
            "tv",
            "overlap",
            "seconds",
        )
        if key in record
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated subset of " + ",".join(METHODS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--hea-layers", type=int, default=4)
    parser.add_argument("--dqas-layers", type=int, default=4)
    parser.add_argument("--dqas-inner-steps", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    methods = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = [name for name in methods if name not in METHODS]
    if unknown:
        parser.error("unknown methods: " + ", ".join(unknown))
    if not methods:
        parser.error("no methods selected")

    task = json.loads(args.task.read_text(encoding="utf-8"))
    if "version" not in task:
        task = pack(task)
    base_resources = json.loads(args.resources.read_text(encoding="utf-8"))
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise SystemExit(
            f"{args.output} is not empty; pass --force to reuse the directory"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    run_dir = args.output / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    protocol = {
        "methods": methods,
        "seeds": list(args.seeds),
        "batch": args.batch,
        "hea_layers": args.hea_layers,
        "dqas_layers": args.dqas_layers,
        "dqas_inner_steps": args.dqas_inner_steps,
        "task_sha256": _hash_json(task),
        "resources": base_resources,
        "environment": _environment(),
        "note": (
            "Exact state-vector diagnostics are computed only after each "
            "method's final circuit is frozen. All methods are allocated the "
            "same configured budget and reserve the final 10% for independent "
            "confirmation; actual spent and any unspent remainder are recorded."
        ),
    }
    for seed in args.seeds:
        settings = dict(base_resources)
        settings["seed"] = int(seed)
        for key in ("budget", "steps", "depth", "limit"):
            value = getattr(args, key)
            if value is not None:
                settings[key] = int(value)
        for method in methods:
            objective = SampledObjective(task)
            record, detail = run_one(
                task,
                settings,
                method,
                objective=objective,
                batch=args.batch,
                hea_layers=args.hea_layers,
                dqas_layers=args.dqas_layers,
                dqas_inner_steps=args.dqas_inner_steps,
            )
            records.append(record)
            _write_json(
                run_dir / f"{method}-seed{int(seed)}.json",
                {"record": record, "detail": detail, "settings": settings},
            )
            print(
                f"{method:10s} seed={seed:<3d} error={record['error']:.6f} "
                f"energy={record.get('energy', float('nan')):.6f} "
                f"spent={record['spent']} depth={record['depth']} "
                f"two={record['two']} seconds={record['seconds']:.2f}",
                flush=True,
            )

    summary = summarize(records)
    protocol["summary"] = summary
    protocol["summary_sha256"] = _hash_json(summary)
    _write_json(args.output / "summary.json", {"protocol": protocol, "records": records})
    _write_json(args.output / "runs.json", records)

    with (args.output / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_csv_row(records[0])))
        writer.writeheader()
        writer.writerows(_csv_row(record) for record in records)

    summary_fields: list[str] = []
    for row in summary:
        for key in row:
            if key not in summary_fields:
                summary_fields.append(key)
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    print("summary:")
    for row in summary:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
