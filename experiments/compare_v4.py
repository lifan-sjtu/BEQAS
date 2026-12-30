"""Paired M2/V4 benchmark using one workbench Hamiltonian and resource file."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.solve_task import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="WorkBench folder with task.json and resources.json")
    parser.add_argument("output", type=Path, help="New output folder")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    task = json.loads((args.source / "task.json").read_bytes())
    resources = json.loads((args.source / "resources.json").read_bytes())
    if task["objective"]["type"] != "hamiltonian":
        parser.error("Use a Hamiltonian task with offline energy diagnostics")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.budget is not None:
        resources["budget"] = args.budget
    # Load the simulator before timing either method.
    from experiments.synthesis import simulate, state
    n = task["n_qubits"]
    simulate(n, state(resources["initial"], n), [])
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = ("distance", "ideal", "confirmed", "spent", "depth", "two", "seconds")
    differences = []
    with (args.output / "pairs.csv").open("w", newline="", encoding="utf8") as handle:
        for index, seed in enumerate(args.seeds):
            row = {"seed": seed}
            for method in (("M2", "V4") if index % 2 == 0 else ("V4", "M2")):
                result = execute(task, dict(resources, method=method, seed=seed),
                                 args.output / f"{method}_seed{seed}")
                for key in metrics:
                    row[f"{method}_{key}"] = result[key]
                if method == "V4":
                    row["v4_lower_four"] = sum(e.get("qa_rank", 0) > 4 for e in result["events"])
                    row["v4_choices"] = sum("qa_rank" in e for e in result["events"])
            delta = row["V4_distance"] - row["M2_distance"]
            row["delta"] = delta
            differences.append(delta)
            if index == 0:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"seed={seed} V4-M2 error={delta:.6f}", flush=True)
    values = np.asarray(differences)
    wins = int(np.sum(values < -1e-8))
    losses = int(np.sum(values > 1e-8))
    summary = dict(pairs=len(values), v4_wins=wins, m2_wins=losses,
                   ties=len(values)-wins-losses, mean_delta=float(values.mean()),
                   median_delta=float(np.median(values)))
    if len(values) > 1:
        samples = np.random.default_rng(2026).choice(values, (10000, len(values)))
        summary["bootstrap95"] = np.quantile(samples.mean(axis=1), [.025, .975]).tolist()
    print(summary)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
