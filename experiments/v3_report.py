"""Run from repository root after all 54 archives are present."""
from experiments.v3_archive import OUT, RAW, CFG, SPEC, SUITES, METHODS, verify
from collections import Counter
from functools import lru_cache
import hashlib
import json
import lzma
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

KEY = ["task", "n", "budget", "seed"]
FACT = ["random", "structure", "allocation", "both"]
REF = SPEC["reference"]


@lru_cache(None)
def reference(task, n):
    from experiments.formal_report import reference as ref

    return ref(n, task)


def audit():
    rows = []
    curves = []
    init = {}
    actors = []
    manifest = (OUT / "SHA256SUMS").read_text().splitlines()
    assert len(manifest) == 54
    for line in manifest:
        sha, file = line.split()
        assert hashlib.sha256((OUT / file).read_bytes()).hexdigest() == sha
        with lzma.open(OUT / file, "rt") as stream:
            for raw in stream:
                r = json.loads(raw)
                verify(r)
                ref, scale = reference(r["task"], r["n"])
                m = r["method"]
                h = r["history"]
                log = r["log"]
                counts = Counter()
                for e in log:
                    p = e["purpose"]
                    k = (
                        "updates"
                        if p.endswith(("+", "-"))
                        else p
                        if p in ("initial", "probe", "race", "final")
                        else "evaluation"
                    )
                    counts[k] += e["shots"]
                gap = r["loss"] - ref
                row = {
                    k: r[k]
                    for k in [*KEY, "method", "loss", "depth", "two", "seconds", "learning_seconds"]
                }
                row.update(
                    ref=ref,
                    scale=scale,
                    gap=gap,
                    norm=gap / scale,
                    success=abs(gap / scale) <= 0.05,
                    calls=len(log),
                    two_shots=sum(e["two_shots"] for e in log),
                    **counts,
                    decisions=len(r["trace"]) if m == "frozen" else len(h),
                )
                if m not in REF:
                    key = tuple(row[k] for k in KEY)
                    if m != "coarse":
                        if key in init:
                            assert init[key] == r["initial"], (key, m)
                        else:
                            init[key] = r["initial"]
                    row.update(
                        restarts=sum(e["action"] == "restart" for e in h),
                        kept=sum(e["retained"] for e in h),
                        initial_won=r["candidate"]["uid"] <= 0,
                        changed_winner=bool(r["race"]) and r["race"][0][0] != r["candidate"]["uid"],
                        mean_pool=np.mean([len(e["pool"]) for e in h]),
                    )
                    for arm in ("train", "explore", "refine"):
                        row["arm_" + arm] = sum(e["cost"] for e in h if e["arm"] == arm)
                    if m in FACT or m in ("short", "classic", "locked_structure", "locked_budget"):
                        for step, e in enumerate(h):
                            actors.append(
                                [
                                    m,
                                    step,
                                    e["action"],
                                    e["arm"],
                                    e["cost"],
                                    e["reward"],
                                    e["retained"],
                                    e["reward"] - e["prediction"]
                                    if e["prediction"] is not None
                                    else np.nan,
                                    e["reward"] - e["scores"][e["arm"]] if e["scores"] else np.nan,
                                ]
                            )
                rows.append(row)
                if m in ["frozen", "v2", "both", "short", "classic", "random", "v2_starts"]:
                    x, y = map(np.asarray, zip(*r["trace"]))
                    for i in range(1, 10):
                        idx = np.searchsorted(x, r["budget"] * i // 10, side="right") - 1
                        if idx >= 0:
                            curves.append([r["budget"], m, i / 10, (y[idx] - ref) / scale])
    df = pd.DataFrame(rows)
    assert len(init) == 540
    assert len(df) == 540 * len(METHODS) and not df.duplicated(KEY + ["method"]).any()
    assert (df.groupby(KEY).size() == len(METHODS)).all()
    df.to_csv(OUT / "runs.csv", index=False, float_format="%.10g")
    a = pd.DataFrame(
        actors,
        columns=[
            "method",
            "step",
            "action",
            "arm",
            "shots",
            "reward",
            "kept",
            "prediction_error",
            "ucb_residual",
        ],
    )
    a.groupby(["method", "action", "arm"]).agg(
        count=("reward", "size"),
        shots=("shots", "sum"),
        reward=("reward", "mean"),
        retained=("kept", "mean"),
    ).to_csv(OUT / "actions.csv")
    a.groupby(["method", "step"])[
        ["reward", "kept", "prediction_error", "ucb_residual"]
    ].mean().to_csv(OUT / "learning.csv")
    trace = pd.DataFrame(curves, columns=["budget", "method", "fraction", "norm"])
    trace.groupby(["budget", "method", "fraction"]).norm.mean().to_csv(OUT / "trajectory.csv")
    return df


def inference(values):
    v = np.array(values, float)
    assert len(v) == 10
    avg = v.mean()
    sd = v.std(ddof=1)
    width = stats.t.ppf(0.975, 9) * sd / np.sqrt(10)
    p = 2 * stats.t.sf(abs(avg) * np.sqrt(10) / sd, 9) if sd > 1e-12 else float(abs(avg) < 1e-12)
    return dict(delta=avg, sd=sd, lo=avg - width, hi=avg + width, p=p)


def analyze(df):
    overall = df.groupby("method").mean(numeric_only=True)
    overall["sd_seed_mean"] = df.groupby(["method", "seed"]).norm.mean().groupby("method").std()
    overall.to_csv(OUT / "overall.csv", float_format="%.9g")
    dims = ["task", "n", "budget", "method"]
    cells = df.groupby(dims).mean(numeric_only=True)
    cells["gap_sd"] = df.groupby(dims).gap.std()
    cells["norm_sd"] = df.groupby(dims).norm.std()
    cells.to_csv(OUT / "cells.csv", float_format="%.9g")
    wide = df.pivot(index=KEY, columns="method", values="norm")
    assert wide.notna().all().all()
    contrasts = {
        "structure_main": (wide.structure - wide.random + wide.both - wide.allocation) / 2,
        "allocation_main": (wide.allocation - wide.random + wide.both - wide.structure) / 2,
        "interaction": wide.both - wide.structure - wide.allocation + wide.random,
    }
    for m in METHODS:
        if m != "both":
            contrasts["both-" + m] = wide.both - wide[m]
    for a, b in SPEC["effects"] + [
        ["v2_starts", "v2"],
        ["short", "uniform_short"],
        ["classic", "frozen"],
    ]:
        contrasts[a + "-" + b] = wide[a] - wide[b]
    outputs = []
    per_cell = []
    details = []
    for name, x in contrasts.items():
        means = x.groupby("seed").mean()
        for seed, y in means.items():
            details.append([name, seed, y])
        outputs.append(
            dict(
                effect=name,
                **inference(means),
                wins=(x < 0).sum(),
                ties=(x == 0).sum(),
                losses=(x > 0).sum(),
            )
        )
        for (task, n, b), v in x.groupby(["task", "n", "budget"]):
            per_cell.append(dict(effect=name, task=task, n=n, budget=b, **inference(v)))
    test = pd.DataFrame(outputs).set_index("effect")
    # Holm correction only within the three factorial terms, all others descriptive.
    p = test.iloc[:3].p.sort_values()
    test.loc[p.index, "holm"] = np.minimum(1, np.maximum.accumulate(p.values * np.arange(3, 0, -1)))
    test.to_csv(OUT / "effects.csv")
    pd.DataFrame(per_cell).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(details, columns=["effect", "seed", "delta"]).to_csv(
        OUT / "seed_effects.csv", index=False
    )
    print(test[["delta", "lo", "hi", "holm"]].round(5))
    print(overall[["norm", "success", "decisions", "calls"]].round(5))
    return test


def plots(df, test):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for name in ["v2", "v2_starts", "both", "classic", "frozen"]:
        d = df[df.method == name]
        g = d.groupby("budget").norm.mean()
        axes[0, 0].plot(g.index, g, "o-", label=name)
        g = d.groupby("task").norm.mean()
        axes[0, 1].plot(g.index, g, "o-", label=name)
    axes[0, 0].set(xlabel="Shots", ylabel="Normalized gap", xticks=[10240, 30720, 99840])
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(ylabel="Normalized gap")
    s = test.loc[
        [
            "structure_main",
            "allocation_main",
            "interaction",
            "both-random",
            "both-classic",
            "both-frozen",
        ]
    ]
    axes[1, 0].errorbar(s.delta, range(len(s)), xerr=s.hi - s.delta, fmt="o")
    axes[1, 0].axvline(0, color="grey", linestyle="--")
    axes[1, 0].set(yticks=range(len(s)), yticklabels=s.index, xlabel="Paired gap change, 95% CI")
    df.groupby("method")[["initial", "updates", "evaluation", "probe", "race", "final"]].mean().loc[
        ["random", "both", "short", "v2", "frozen"]
    ].plot.barh(stacked=True, ax=axes[1, 1])
    axes[1, 1].legend(fontsize=7, ncol=3)
    axes[1, 1].set_xlabel("Average shots")
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    s = pd.read_csv(OUT / "trajectory.csv")
    for m, g in s[s.budget == 30720].groupby("method"):
        axes[0].plot(g.fraction * 30720, g.norm, label=m)
    axes[0].set(xlabel="Cumulative shots", ylabel="Search gap (selection biased)")
    axes[0].legend(fontsize=7)
    l = pd.read_csv(OUT / "learning.csv")
    for m in FACT:
        g = l[(l.method == m) & (l.step < 20)]
        axes[1].plot(g.step, g.reward, label=m)
    axes[1].set(xlabel="Decision (surviving runs)", ylabel="Mean reward")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=160)


if __name__ == "__main__":
    data = audit()
    tests = analyze(data)
    plots(data, tests)
