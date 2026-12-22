"""Formal suite. Set BLAS threads to one before starting spawned workers."""
import os

for env in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from itertools import product
from time import perf_counter
import torch
from experiments.formal_backend import Kernel
from experiments.joint import run
from experiments.paired_research import frozen

CFG = json.loads(Path("configs/formal_v2.json").read_bytes())
ROOT = Path("results/matrix-v2")


def problem(name, n):
    def word(q, p):
        return "I" * q + p + "I" * (n - q - len(p))

    if name == "ising":
        terms = [[-1.0, word(i, "ZZ")] for i in range(n - 1)] + [
            [-0.7, word(i, "X")] for i in range(n)
        ]
    elif name == "heisenberg":
        terms = [[1.0, word(i, p)] for i in range(n - 1) for p in ("XX", "YY", "ZZ")]
    elif name == "maxcut":
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
        if n > 3:
            edges.append((0, 2))
        terms = [[0.5, "".join("Z" if k in edge else "I" for k in range(n))] for edge in edges]
        return dict(
            version=1,
            n_qubits=n,
            measurement="Z" * n,
            decoder=dict(type=name, graph="\n".join(f"{i} {j}" for i, j in edges)),
            objective=dict(
                type="diagonal_ising", direction="min", offset=-len(edges) / 2, terms=terms
            ),
        )
    elif name in ("ghz", "w", "cluster"):
        target = (
            name
            if name != "cluster"
            else " ".join(str((-1) ** ((x & (x >> 1)).bit_count())) for x in range(1 << n))
        )
        return dict(version=2, n_qubits=n, objective=dict(type="state", target=target))
    else:
        raise ValueError(name)
    return dict(
        version=2,
        n_qubits=n,
        objective=dict(type="hamiltonian", direction="min", terms=terms, offset=0),
    )


def constraints(n, b, seed):
    return dict(
        initial="0" * n,
        gates=CFG["gates"],
        edges=[[i, j] for i in range(n) for j in range(n) if abs(i - j) == 1],
        depth=CFG["depth"],
        limit=CFG["limit"],
        steps=1,
        budget=b,
        seed=seed,
    )


def check(r, b):
    spent = 0
    frozen = False
    final = 0
    for e in r["log"]:
        assert e["shots"] > 0 and (not frozen or e["purpose"] == "final")
        frozen = e["purpose"] == "final"
        spent += e["shots"]
        if frozen:
            final += e["shots"]
        assert e["remaining"] == b - spent >= 0
    assert spent == r["spent"] == b and final == r["final"] == b // 10


def job(args):
    n, name, b, method, p, seeds = args
    torch.set_num_threads(1)
    task = problem(name, n)
    batch = CFG["budgets"][str(b)]
    directory = ROOT / f"{n}-{name}-{b}-{p}"
    directory.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        dest = directory / f"{method}-{seed}.json.gz"
        if dest.exists():
            with gzip.open(dest, "rt") as f:
                check(json.load(f), b)
            continue
        cfg = constraints(n, b, seed)
        obj = Kernel(task, p)
        if method == "frozen":
            r = frozen(task, cfg, obj)
        elif method in CFG["legacy"]:
            diagnostic = method in ("cost", "shadow", "feature")
            r = run(
                task,
                cfg,
                "full" if diagnostic else method,
                batch=batch,
                objective=obj,
                probe_control=method if diagnostic else "normal",
            )
        else:
            from experiments.adaptive import solve

            r = solve(obj, cfg, batch, method)
        check(r, b)
        r.update(n=n, task=name, budget=b, method=method, noise=p)
        with gzip.open(dest.with_suffix(".tmp"), "wt", encoding="utf8", compresslevel=2) as f:
            json.dump(r, f, allow_nan=False, separators=(",", ":"))
        dest.with_suffix(".tmp").replace(dest)
    return args[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["legacy", "adaptive", "noise"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10)
    args = ap.parse_args()
    noise = args.suite == "noise"
    cases = list(
        product(
            CFG["sizes"],
            CFG["noise_tasks"] if noise else CFG["tasks"],
            [30720] if noise else list(map(int, CFG["budgets"])),
            ["blind", "v2"] if noise else CFG[args.suite],
            CFG["noise"] if noise else [0],
        )
    )
    cases.sort(key=lambda x: (x[3] == "frozen", -x[2], x[0]))
    start = perf_counter()
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(job, (*case, CFG["seeds"][args.start : args.end])) for case in cases]
        for i, f in enumerate(as_completed(pending), 1):
            print(i, len(cases), round(perf_counter() - start, 2), f.result(), flush=True)


if __name__ == "__main__":
    main()
