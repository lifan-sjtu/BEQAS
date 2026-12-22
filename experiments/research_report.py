"""Aggregate raw runs; never imported by either search loop."""
from pathlib import Path
from collections import Counter
import json
import gzip
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
from experiments.objectives import SampledObjective
from beqas.analysis.exact import hamiltonian_matrix

OUT = Path("docs/research")


def load(folder):
    for path in sorted((OUT / folder).glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            yield json.load(f)


def paired():
    cfg = json.loads(Path("configs/research.json").read_bytes())
    obj = SampledObjective(cfg["task"])
    ref = np.linalg.eigvalsh(hamiltonian_matrix(obj.hamiltonian)).min() + obj.raw_offset
    print("reference", ref)
    rows, actions, curves = [], [], []
    for r in load("paired"):
        log = r["log"]
        assert sum(e["shots"] for e in log) == r["spent"] == 10240
        assert all(e["purpose"] == "final" for e in log[-len(obj.groups) :])
        method, seed = r["method"], r["seed"]
        costs = Counter()
        for event in log:
            p = event["purpose"]
            category = (
                "verify"
                if p == "final"
                else "probe"
                if p == "probe"
                else "refine"
                if p == "refine"
                else "train"
                if p.endswith(("+", "-"))
                else "explore"
            )
            costs[category] += event["shots"]
        for x, y in r["trace"]:
            curves.append(dict(method=method, seed=seed, shots=x, sampled_gap=y - ref))
        for step, h in enumerate(r["history"]):
            actions.append(
                dict(
                    method=method,
                    seed=seed,
                    step=step,
                    action=h["action"],
                    forced=h["forced"],
                    accepted=h.get("accepted"),
                    reward=h.get("reward"),
                    pred_error=h.get("prediction_error"),
                    depth=round(h["features"][0] * cfg["settings"]["depth"]),
                    snr=(h["probe"] or {}).get("snr"),
                    outcome=(h["probe"] or {}).get("reason"),
                )
            )
        rows.append(
            dict(
                method=method,
                seed=seed,
                energy=r["loss"],
                gap=r["loss"] - ref,
                success=abs(r["loss"] - ref) <= 0.1,
                depth=r["depth"],
                two=r["two"],
                shots=r["spent"],
                group_calls=len(log),
                two_shots=sum(e["two_shots"] for e in log),
                wall=r["seconds"],
                train_sec=r["learning_seconds"],
                **costs,
            )
        )
    df = pd.DataFrame(rows).fillna(0).sort_values(["method", "seed"])
    assert len(df) == len(cfg["methods"]) * len(cfg["seeds"])
    df.to_csv(OUT / "runs.csv", index=False)
    wide = df.pivot(index="seed", columns="method", values="gap")
    assert not wide.isna().any().any()
    result = df.groupby("method").mean(numeric_only=True).drop(columns=["seed"])
    result["sd"] = wide.std()
    diff = wide.sub(wide.full, axis=0)
    result["delta"] = diff.mean()
    radius = t.ppf(0.975, len(wide) - 1) * diff.sem()
    result["lo"] = result.delta - radius
    result["hi"] = result.delta + radius
    result.to_csv(OUT / "paired.csv")
    print(result[["gap", "sd", "success", "delta", "lo", "hi"]].round(4).to_string())
    a = pd.DataFrame(actions)
    a.to_csv(OUT / "actions.csv", index=False)
    print(a[a.method == "full"].groupby(["forced", "action"]).size())
    curves = pd.DataFrame(curves)
    curves.to_csv(OUT / "trace.csv", index=False)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].errorbar(result.gap, range(len(result)), xerr=result.sd, fmt="o")
    ax[0, 0].set(
        yticks=range(len(result)), yticklabels=result.index, xlabel="Final sampled gap ± SD"
    )
    result[["explore", "train", "probe", "refine", "verify"]].plot.barh(stacked=True, ax=ax[0, 1])
    ax[0, 1].legend(ncol=3, fontsize=7)
    ax[0, 1].set_xlabel("Mean charged shots")
    for name in ("full", "no_probe", "fixed", "frozen"):
        grid = np.arange(128, 9217, 128)
        paths = []
        for _, g in curves[curves.method == name].groupby("seed"):
            idx = np.searchsorted(g.shots, grid, side="right") - 1
            paths.append(np.where(idx >= 0, g.sampled_gap.values[idx], np.nan))
        ax[1, 0].plot(grid, np.nanmean(paths, axis=0), label=name)
    ax[1, 0].set(xlabel="Search shots", ylabel="Sampled leader gap (selection biased)")
    ax[1, 0].legend()
    full = a[a.method == "full"]
    full.groupby("step")[["reward", "pred_error"]].mean().plot(ax=ax[1, 1], marker="o")
    ax[1, 1].set(
        xlabel="Decision (surviving runs)", ylabel="Online reward / signed prediction error"
    )
    fig.tight_layout()
    fig.savefig(OUT / "paired.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for method in ("full", "no_policy", "static"):
        g = a[a.method == method].groupby("depth").snr.median().dropna()
        ax[0].plot(g.index, g.values, "o-", label=method)
    ax[0].set(xlabel="Logical depth", ylabel="Median local SNR")
    ax[0].legend()
    for method in ("full", "no_probe", "fixed"):
        g = df[df.method == method]
        ax[1].plot(g.seed, g.gap, "o-", label=method)
    ax[1].legend()
    ax[1].set(xlabel="Seed", ylabel="Final sampled gap")
    fig.tight_layout()
    fig.savefig(OUT / "diagnosis.png")


def noise():
    data = pd.DataFrame(
        [
            {k: r[k] for k in ("task", "seed", "strength", "value", "spent", "depth", "two")}
            for r in load("noise")
        ]
    )
    assert len(data) == 45
    blind = pd.DataFrame(
        [{k: r[k] for k in ("task", "seed", "strength", "value")} for r in load("blind")]
    )
    assert len(blind) == 30
    data = data.merge(
        blind.rename(columns={"value": "blind"}),
        how="left",
        on=["task", "seed", "strength"],
        validate="1:1",
    )
    data.to_csv(OUT / "noise.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (name, g) in zip(axes, data.groupby("task")):
        v = g.groupby("strength").value.agg(["mean", "std"])
        b = g.groupby("strength").blind.mean().dropna()
        print(name, v["mean"].to_list(), b.to_list())
        ax.plot(b.index, b.values, "s--", label="blind search")
        ax.errorbar(v.index, v["mean"], yerr=v["std"], marker="o", label="in-channel")
        ax.legend(fontsize=8)
        ax.set(title=name, xlabel="Synthetic p", ylabel="Fidelity" if name == "ghz" else "Energy")
    fig.tight_layout()
    fig.savefig(OUT / "noise.png")


if __name__ == "__main__":
    paired()
    noise()
