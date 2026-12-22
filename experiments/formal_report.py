"""Offline audit and aggregation. No module here is used by the controller."""
import argparse
import gzip
import json
import lzma
from collections import Counter
from functools import lru_cache
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
from experiments.matrix import ROOT, CFG, problem, check, Kernel
from beqas.analysis.exact import exact_ground_energy

OUT = Path("docs/formal_v2")
RAW = OUT / "raw"
KEY = ["n", "task", "budget", "seed", "noise"]


@lru_cache(None)
def reference(n, name):
    obj = Kernel(problem(name, n))
    if obj.kind == "state":
        return -1.0, 1.0
    return exact_ground_energy(obj.hamiltonian) + obj.raw_offset, sum(g.bound for g in obj.groups)


def costs(r):
    categories = Counter()
    for e in r["log"]:
        p = e["purpose"]
        k = (
            "verification"
            if p == "final"
            else "probe"
            if p == "probe"
            else "reevaluation"
            if p == "refine"
            else "training"
            if p.endswith(("+", "-"))
            else "screening"
        )
        categories[k] += e["shots"]
    return categories


def flatten(r):
    ref, scale = reference(r["n"], r["task"])
    gap = r["loss"] - ref
    row = {k: r[k] for k in KEY + ["method", "loss", "depth", "two", "seconds", "learning_seconds"]}
    log = r["log"]
    c = costs(r)
    h = r["history"]
    before_freeze = 0
    for e in reversed(log):
        if e["purpose"] == "final":
            continue
        if e["purpose"] != "refine":
            break
        before_freeze += e["shots"]
    row.update(
        reference=ref,
        scale=scale,
        gap=gap,
        normalized=gap / scale,
        success=abs(gap / scale) <= 0.05,
        group_calls=len(log),
        two_shots=sum(e["two_shots"] for e in log),
        sample_seconds=sum(e["seconds"] for e in log),
        **c,
        tail_refine=before_freeze,
        decisions=len(h),
        overrides=sum(bool(x.get("forced")) for x in h),
        guard=sum(bool(x.get("guard")) for x in h),
        deletions=sum(x["action"] == "drop" for x in h),
        accepted=sum(bool(x.get("accepted")) for x in h),
        stopping=int(bool(h and h[-1]["action"] == "stop")),
    )
    return row


def bundles(suite):
    noise = suite == "noise"
    methods = ["blind", "v2"] if noise else CFG[suite]
    for n, name in product(CFG["sizes"], CFG["noise_tasks"] if noise else CFG["tasks"]):
        yield n, name, product(
            [30720] if noise else map(int, CFG["budgets"]),
            methods,
            CFG["noise"] if noise else [0],
            CFG["seeds"],
        )


def pack(suite):
    RAW.mkdir(parents=True, exist_ok=True)
    for n, name, items in bundles(suite):
        dest = RAW / f"{suite}-{n}-{name}.jsonl.xz"
        with lzma.open(dest.with_suffix(".tmp"), "wb", preset=2) as f:
            for b, m, p, seed in items:
                src = ROOT / f"{n}-{name}-{b}-{p}" / f"{m}-{seed}.json.gz"
                with gzip.open(src, "rb") as inp:
                    raw = inp.read()
                    r = json.loads(raw)
                    assert [r[k] for k in KEY + ["method"]] == [n, name, b, seed, p, m]
                    check(r, b)
                    f.write(raw + b"\n")
        dest.with_suffix(".tmp").replace(dest)
        print(dest, flush=True)


def interval(v):
    v = np.array(v, float)
    d = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [len(v), v.mean(), v.std(ddof=1), v.mean() - d, v.mean() + d]


def paired(df, keys, base):
    rows = []
    for key, block in df.groupby(keys):
        if not isinstance(key, tuple):
            key = (key,)
        wide = block.groupby(["seed", "method"]).normalized.mean().unstack()
        assert wide.notna().all().all() and len(wide) == 10
        for m in wide:
            rows.append([*key, m, *interval(wide[m] - wide[base])])
    return pd.DataFrame(rows, columns=keys + ["method", "seeds", "paired_delta", "sd", "lo", "hi"])


def aggregate():
    rows, decisions, curves = [], [], []
    for src in sorted(RAW.glob("*.jsonl.xz")):
        with lzma.open(src, "rb") as f:
            for line in f:
                r = json.loads(line)
                check(r, r["budget"])
                row = flatten(r)
                rows.append(row)
                if r["noise"]:
                    continue
                key = {k: row[k] for k in KEY + ["method"]}
                depth = 1
                for j, e in enumerate(r["history"]):
                    pr = e.get("probe") or {}
                    decisions.append(
                        dict(
                            **key,
                            step=j,
                            action=e["action"],
                            arm=e.get("arm"),
                            cost=e["cost"],
                            forced=e.get("forced", False),
                            guard=e.get("guard", False),
                            reward=e.get("reward"),
                            snr=e.get("snr", pr.get("snr")),
                            reason=pr.get("reason"),
                            accepted=e.get("accepted", False),
                            depth=depth
                            if "context" in e
                            else round(e["features"][0] * CFG["depth"]),
                            residual=(e["reward"] - e["predictions"][e["arm"]])
                            if e.get("predictions")
                            else None,
                        )
                    )
                    if e.get("accepted"):
                        from experiments.synthesis import resources

                        depth = resources(e["candidate"]["circuit"], r["n"])[0]
                if r["method"] in ("v2", "full", "no_probe", "frozen", "static_v2", "no_signal"):
                    shots, loss = map(np.array, zip(*r["trace"]))
                    for i in range(1, 10):
                        j = np.searchsorted(shots, r["budget"] * i // 10, side="right") - 1
                        if j >= 0:
                            curves.append(
                                dict(
                                    **key,
                                    fraction=i / 10,
                                    normalized=(loss[j] - row["reference"]) / row["scale"],
                                )
                            )
    df = pd.DataFrame(rows).fillna(0)
    assert not df.duplicated(KEY + ["method"]).any()
    assert len(df) == sum(
        1 for s in ["legacy", "adaptive", "noise"] for _, _, it in bundles(s) for _ in it
    )
    df.to_csv(OUT / "runs.csv", index=False, float_format="%.9g")
    a = pd.DataFrame(decisions)
    a.to_csv(
        OUT / "actions.csv.gz",
        index=False,
        float_format="%.7g",
        compression={"method": "gzip", "mtime": 0},
    )
    df, noise = df[df.noise == 0], df[df.noise > 0]
    dims = ["n", "task", "budget", "method"]
    means = df.groupby(dims).mean(numeric_only=True).drop(columns=["seed", "noise"])
    means["gap_sd"] = df.groupby(dims).gap.std()
    means["normalized_sd"] = df.groupby(dims).normalized.std()
    means.to_csv(OUT / "cells.csv", float_format="%.8g")
    paired(df, ["n", "task", "budget"], "v2").to_csv(OUT / "paired.csv", index=False)
    paired(noise, ["n", "task", "noise"], "blind").to_csv(OUT / "noise_paired.csv", index=False)
    noise.groupby(["n", "task", "noise", "method"]).gap.agg(["mean", "std"]).to_csv(
        OUT / "noise.csv"
    )
    overall = df.groupby("method").mean(numeric_only=True)
    ci = paired(df, ["noise"], "v2").set_index("method")
    overall = overall.join(ci.drop(columns=["noise"]))
    overall.to_csv(OUT / "overall.csv", float_format="%.8g")
    print(
        overall[["normalized", "success", "paired_delta", "lo", "hi", "probe", "decisions"]]
        .round(5)
        .to_string()
    )
    wide = df.pivot(index=KEY, columns="method", values="normalized")
    contrasts = []
    for left, right in [
        ("cost", "no_probe"),
        ("shadow", "cost"),
        ("feature", "shadow"),
        ("full", "feature"),
        ("full", "no_probe"),
        ("v2", "full"),
        ("v2", "no_signal"),
        ("v2", "no_budget"),
        ("v2", "cold"),
        ("v2", "static_v2"),
        ("v2", "no_guard"),
    ]:
        x = wide[left] - wide[right]
        contrasts.append(
            [left, right, *interval(x.groupby(level="seed").mean()), (x > 0).sum(), (x < 0).sum()]
        )
    pd.DataFrame(
        contrasts, columns=["left", "right", "seeds", "delta", "sd", "lo", "hi", "worse", "better"]
    ).to_csv(OUT / "contrasts.csv", index=False)
    curves = (
        pd.DataFrame(curves)
        .groupby(["method", "budget", "fraction"])
        .normalized.mean()
        .reset_index()
    )
    curves.to_csv(OUT / "trajectory.csv", index=False)
    a[a.method == "v2"].groupby(["budget", "arm"]).agg(
        count=("cost", "size"),
        total=("cost", "sum"),
        avg_reward=("reward", "mean"),
        accept=("accepted", "mean"),
    ).to_csv(OUT / "allocation.csv")
    plots(df, a, curves, noise)


def plots(df, a, curves, noise):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    focus = ["v2", "full", "no_probe", "frozen", "no_signal", "static_v2"]
    for m in focus:
        z = df[df.method == m].groupby("budget").normalized.mean()
        ax[0, 0].plot(z.index, z.values, "o-", label=m)
        y = curves[(curves.method == m) & (curves.budget == 30720)]
        ax[0, 1].plot(y.fraction * 30720, y.normalized, label=m)
    ax[0, 0].set(
        xlabel="Budget (shots)", ylabel="Final normalized gap", xticks=sorted(df.budget.unique())
    )
    ax[0, 0].legend(fontsize=8, ncol=2)
    ax[0, 1].set(xlabel="Cumulative shots", ylabel="Selected gap (selection biased)")
    full = a[a.method == "v2"]
    full.groupby(["budget", "arm"]).cost.sum().unstack().div(180).plot.bar(
        stacked=True, ax=ax[1, 0], rot=0
    )
    ax[1, 0].set(ylabel="Mean package spend (shots)")
    full.groupby("step")[["reward", "residual"]].mean().plot(ax=ax[1, 1], marker=".")
    ax[1, 1].set(ylabel="Mean / surviving runs", xlabel="Online step")
    fig.tight_layout()
    fig.savefig(OUT / "study.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in ("v2", "full", "no_probe", "no_signal"):
        z = df[df.method == m].groupby("task").normalized.mean()
        ax[0].plot(z.index, z.values, "o-", label=m)
    ax[0].set(ylabel="Normalized gap")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8)
    for task in ("ising", "ghz"):
        base = df[(df.task == task) & (df.method == "v2") & (df.budget == 30720)].normalized.mean()
        for m in ["blind", "v2"]:
            z = noise[(noise.method == m) & (noise.task == task)].groupby("noise").normalized.mean()
            ax[1].plot([0, *z.index], [base, *z.values], "o-", label=task + " " + m)
    ax[1].legend(fontsize=8)
    ax[1].set(xlabel="Terminal noise p", ylabel="Normalized gap")
    fig.tight_layout()
    fig.savefig(OUT / "tasks.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["adaptive", "legacy", "noise", "aggregate", "calibration"]
    )
    action = parser.parse_args().action
    if action == "aggregate":
        aggregate()
    elif action == "calibration":
        RAW.mkdir(parents=True, exist_ok=True)
        for split, total in (("train", 30), ("validation", 90)):
            files = sorted((ROOT / split).glob("*.json.gz"))
            assert len(files) == total
            with lzma.open(RAW / f"{split}.xz", "wt", preset=2) as f:
                for path in files:
                    r = json.load(gzip.open(path))
                    check(r, 10240)
                    f.write(json.dumps([path.name, r], separators=(",", ":")) + "\n")
    else:
        pack(action)
