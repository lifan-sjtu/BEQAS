from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt

from beqas.search import load_config, run_search, with_overrides


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"cannot encode {type(value)!r}")


def _versions() -> dict[str, str]:
    packages = ["beqas", "deepquantum", "torch", "numpy", "scipy", "matplotlib", "PyYAML", "pandas"]
    result: dict[str, str] = {"python": sys.version.replace("\n", " ")}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        result["git_commit"] = "not-a-git-checkout"
    return result


def _plot_sampled(events: list[dict[str, object]], path: Path) -> None:
    points = [event for event in events if event.get("type") == "selection_decision"]
    if not points:
        return
    xs = [int(event["spent"]) for event in points]
    incumbent = [event["incumbent_energy"] for event in points]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.step(xs, incumbent, where="post")
    axis.set_xlabel("Cumulative actual shots")
    axis.set_ylabel("Sampled incumbent energy")
    axis.set_title("BEQAS finite-shot convergence")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(defer=False) -> None:
    parser = argparse.ArgumentParser(description="Run a budget-aware QAS experiment")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", choices=["B0", "B1", "B2", "M1", "M2", "A1", "C1"])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = with_overrides(load_config(args.config), method=args.method, budget=args.budget)
    method = config["search"]["method"].upper()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or Path("results") / f"{method}_n{config['task']['n_qubits']}_s{args.seed}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    with (output / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(_versions(), handle, ensure_ascii=False, indent=2)

    event_path = output / "events.jsonl"
    captured: list[dict[str, object]] = []

    def event_sink(event: dict[str, object]) -> None:
        captured.append(event)
        with event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=_json_default, ensure_ascii=False) + "\n")

    import time
    start = time.perf_counter()
    result = run_search(config, args.seed, event_sink=event_sink)
    elapsed = time.perf_counter() - start
    with (output / "best_circuit.json").open("w", encoding="utf-8") as handle:
        json.dump(result.selected.to_dict(), handle, default=_json_default, ensure_ascii=False, indent=2)
    (output / "best_circuit.qasm").write_text(result.selected.genome.to_qasm(), encoding="utf-8")
    result.ledger.write_csv(output / "budget.csv")
    metrics = {
        "method": result.method,
        "seed": result.seed,
        "n_qubits": config["task"]["n_qubits"],
        "budget_limit": result.ledger.limit,
        "shots_spent": result.ledger.spent,
        "shots_search": result.ledger.spent_search,
        "shots_final": result.ledger.spent_final,
        "shots_unused": result.ledger.limit - result.ledger.spent,
        "search_energy": result.search_estimate.energy,
        "search_hoeffding_radius": result.search_estimate.hoeffding_radius,
        "confirmed_energy": result.final_estimate.energy,
        "confirmed_standard_error": result.final_estimate.standard_error,
        "confirmed_hoeffding_radius": result.final_estimate.hoeffding_radius,
        "depth": result.selected.genome.depth,
        "cnot_count": result.selected.genome.cnot_count,
        "parameter_count": result.selected.genome.parameter_count,
        "candidates_evaluated": result.candidates_evaluated,
        "crossover_children": sum(
            event.get("type") == "candidate_evaluated"
            and event.get("stage") == "screen"
            and event.get("operation") == "gate_prefix_suffix_crossover"
            for event in captured
        ),
        "mutation_warmup_children": sum(
            event.get("type") == "candidate_evaluated"
            and str(event.get("operation", "")).startswith("mutation_warmup:")
            for event in captured
        ),
        "mutation_fallback_children": sum(
            event.get("type") == "candidate_evaluated"
            and str(event.get("operation", "")).startswith("mutation_fallback:")
            for event in captured
        ),
        "termination_reason": result.termination_reason,
        "selected_candidate_id": result.selected.candidate_id,
        "offline_status": "pending",
        "search_seconds": elapsed,
    }
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    _plot_sampled(captured, output / "convergence_sampled.png")

    if defer:
        return
    # Exact diagnostics run in a separate process after final selection is frozen.
    subprocess.run(
        [sys.executable, "-m", "experiments.offline", "--result", str(output)],
        check=True,
    )
    print(output.resolve())


if __name__ == "__main__":
    main()

