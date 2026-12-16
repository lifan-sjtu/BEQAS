from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize raw BEQAS result directories")
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for path in args.root.rglob("metrics.json"):
        with path.open(encoding="utf-8") as handle:
            row = json.load(handle)
        row["result_dir"] = str(path.parent)
        rows.append(row)
    if not rows:
        raise SystemExit("no metrics.json files found")
    frame = pd.DataFrame(rows)
    frame.to_csv(args.root / "summary.csv", index=False)
    complete = frame[frame["offline_status"] == "complete"].copy()
    if not complete.empty:
        fig, axis = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(data=complete, x="method", y="energy_error", hue="n_qubits", ax=axis)
        axis.set_title("Final offline energy error at equal budget")
        fig.tight_layout()
        fig.savefig(args.root / "energy_error_boxplot.png", dpi=160)
        plt.close(fig)
    resources = frame.groupby("method", as_index=False)[["depth", "cnot_count", "shots_spent"]].mean()
    resources.to_csv(args.root / "resource_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    sns.barplot(data=resources, x="method", y="depth", ax=axes[0])
    sns.barplot(data=resources, x="method", y="cnot_count", ax=axes[1])
    axes[0].set_title("Mean circuit depth")
    axes[1].set_title("Mean CNOT count")
    fig.tight_layout()
    fig.savefig(args.root / "resource_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

