from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METRICS = (
    "energy_error",
    "confirmed_energy",
    "shots_spent",
    "search_seconds",
    "depth",
    "cnot_count",
    "parameter_count",
    "candidates_evaluated",
    "crossover_children",
    "mutation_warmup_children",
    "mutation_fallback_children",
)


def _config_signature(result_dir: Path) -> str:
    config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    config.get("search", {}).pop("method", None)
    return json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _load_runs(root: Path, method: str) -> dict[tuple[str, int, int], dict[str, Any]]:
    runs: dict[tuple[str, int, int], dict[str, Any]] = {}
    for metrics_path in root.rglob("metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if str(metrics.get("method", "")).upper() != method.upper():
            continue
        if metrics.get("offline_status") != "complete" or "energy_error" not in metrics:
            raise SystemExit(f"offline exact diagnostics are incomplete: {metrics_path}")
        signature = _config_signature(metrics_path.parent)
        key = (signature, int(metrics["n_qubits"]), int(metrics["seed"]))
        if key in runs:
            raise SystemExit(f"duplicate {method} run for n={key[1]}, seed={key[2]}")
        runs[key] = metrics
    return runs


def _bootstrap_mean_interval(values: np.ndarray, *, seed: int, draws: int = 10_000) -> tuple[float, float]:
    if values.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(draws, values.size))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two completed BEQAS methods")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", default="M2")
    parser.add_argument("--candidate", default="C1")
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    args = parser.parse_args()

    baseline = _load_runs(args.root, args.baseline)
    candidate = _load_runs(args.root, args.candidate)
    shared = sorted(set(baseline) & set(candidate), key=lambda item: (item[1], item[2], item[0]))
    if not shared:
        raise SystemExit("no paired runs found; check methods, seeds, and task/search configuration")
    missing_baseline = set(candidate) - set(baseline)
    missing_candidate = set(baseline) - set(candidate)
    if missing_baseline or missing_candidate:
        raise SystemExit(
            f"unpaired runs found: missing {args.baseline}={len(missing_baseline)}, "
            f"missing {args.candidate}={len(missing_candidate)}; use the same seed list and config"
        )

    pair_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for index, key in enumerate(shared):
        left = baseline[key]
        right = candidate[key]
        pair = {"n_qubits": key[1], "seed": key[2]}
        for metric in METRICS:
            if metric in left and metric in right:
                pair[f"{args.baseline}_{metric}"] = left[metric]
                pair[f"{args.candidate}_{metric}"] = right[metric]
                pair[f"{args.candidate}_minus_{args.baseline}_{metric}"] = right[metric] - left[metric]
        pair_rows.append(pair)

    pairs = pd.DataFrame(pair_rows)
    for metric_index, metric in enumerate(METRICS):
        difference_column = f"{args.candidate}_minus_{args.baseline}_{metric}"
        if difference_column not in pairs:
            continue
        values = pairs[difference_column].to_numpy(dtype=float)
        low, high = _bootstrap_mean_interval(values, seed=args.bootstrap_seed + metric_index)
        summary_rows.append(
            {
                "metric": metric,
                "paired_runs": int(values.size),
                f"{args.baseline}_mean": float(pairs[f"{args.baseline}_{metric}"].mean()),
                f"{args.candidate}_mean": float(pairs[f"{args.candidate}_{metric}"].mean()),
                "mean_candidate_minus_baseline": float(values.mean()),
                "median_candidate_minus_baseline": float(np.median(values)),
                "bootstrap_95pct_mean_difference_low": low,
                "bootstrap_95pct_mean_difference_high": high,
                "candidate_lower_count": int(np.sum(values < 0)),
                "baseline_lower_count": int(np.sum(values > 0)),
                "ties": int(np.sum(values == 0)),
            }
        )

    pair_path = args.root / "paired_differences.csv"
    summary_path = args.root / "paired_comparison.csv"
    pairs.to_csv(pair_path, index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)
    primary = summary[summary.metric == "energy_error"].iloc[0]
    print(f"Paired runs: {len(shared)}")
    print(
        "Primary metric (exact offline energy error; lower is better): "
        f"mean {args.candidate}-{args.baseline} = "
        f"{primary['mean_candidate_minus_baseline']:.6g}; "
        f"bootstrap 95% interval [{primary['bootstrap_95pct_mean_difference_low']:.6g}, "
        f"{primary['bootstrap_95pct_mean_difference_high']:.6g}]; "
        f"{args.candidate} lower in {int(primary['candidate_lower_count'])}/ {len(shared)} pairs"
    )
    print(f"Wrote {pair_path} and {summary_path}")


if __name__ == "__main__":
    main()
