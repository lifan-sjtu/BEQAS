"""New paired runs, including fresh external anchors. Run from the project root."""
from experiments.matrix import CFG, constraints, problem, Kernel, check
import json, gzip, argparse, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from itertools import product
from time import perf_counter
from experiments.adaptive import solve
from experiments.paired_research import frozen

SPEC = json.loads(Path("configs/formal_v3.json").read_bytes())
ROOT = Path("results/v3")


def evaluate(case):
    torch.set_num_threads(1)
    name, n, b, method, seeds = case
    folder = ROOT / f"{name}-{n}-{b}"
    folder.mkdir(parents=True, exist_ok=True)
    task = problem(name, n)
    for seed in seeds:
        path = folder / f"{method}-{seed}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as stream:
                check(json.load(stream), b)
            continue
        cfg = constraints(n, b, seed)
        backend = Kernel(task)
        if method == "frozen":
            row = frozen(task, cfg, backend)
        elif method in ("v2", "v2_starts"):
            row = solve(
                backend, cfg, CFG["budgets"][str(b)], "v2", initial_pool=method == "v2_starts"
            )
        else:
            from experiments.pooled import search

            row = search(backend, cfg, method, SPEC)
        row.update(task=name, n=n, budget=b, method=method, seed=seed)
        check(row, b)
        with gzip.open(path.with_suffix(".tmp"), "wt", compresslevel=2) as stream:
            json.dump(row, stream, separators=(",", ":"), allow_nan=False)
        path.with_suffix(".tmp").replace(path)
    return case[:4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["reference", "matched", "controls"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10)
    args = p.parse_args()
    cases = list(
        product(
            CFG["tasks"],
            CFG["sizes"],
            sorted(map(int, SPEC["batches"]), reverse=True),
            SPEC[args.suite],
        )
    )
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(evaluate, (*case, CFG["seeds"][args.start : args.end])) for case in cases
        ]
        for i, f in enumerate(as_completed(jobs), 1):
            print(i, len(cases), int(perf_counter() - start), f.result(), flush=True)


if __name__ == "__main__":
    main()
