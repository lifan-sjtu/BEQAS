"""Reproduce the matched-budget benchmark. Use a new output folder per experiment."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from experiments.joint import run
from experiments.objectives import SampledObjective
from experiments.tasks import configuration
from experiments.synthesis import resources
from beqas.search.unified import search


def frozen(task, c, backend=None):
    start = perf_counter()
    obj = backend if backend is not None else SampledObjective(task)
    cfg = configuration(task, c)
    sample = obj.sample
    validation = np.random.default_rng(np.random.SeedSequence(c["seed"]).spawn(3)[1])
    log = []
    spent = 0

    def counted(circuit, group, shots, rng):
        nonlocal spent
        # This configuration exactly fills all complete batches.
        final = spent >= c["budget"] - c["budget"] // 10
        stamp = perf_counter()
        result = sample(circuit, group, shots, validation if final else rng)
        spent += shots
        log.append(
            dict(
                group=group.group_id,
                shots=shots,
                seconds=perf_counter() - stamp,
                remaining=c["budget"] - spent,
                two_shots=shots * resources(circuit, obj.n)[1],
            )
        )
        return result

    obj.sample = counted
    best, ledger, trace, events = search(obj, cfg, *obj.space(cfg))
    assert ledger.remaining_search == 0
    for i, event in enumerate(events):
        m = len(obj.groups)
        for row in log[i * m : (i + 1) * m]:
            row.update(uid=event["stream"], purpose=event["purpose"])
    depth, two = resources(best.circuit, obj.n)
    return dict(
        method="frozen",
        seed=c["seed"],
        loss=-best.score,
        depth=depth,
        two=two,
        candidate=dict(circuit=best.circuit),
        spent=spent,
        final=ledger.spent_final,
        trace=[[x, -v] for x, v in trace],
        log=log,
        history=[],
        learning_seconds=0.0,
        seconds=perf_counter() - start,
        events=events,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/research.json"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_bytes())
    torch.set_num_threads(1)
    for seed in cfg["seeds"][args.start : args.end]:
        c = dict(cfg["settings"], seed=seed)
        for method in cfg["methods"]:
            path = args.output / f"{method}-{seed}.json.gz"
            if path.exists():
                raise FileExistsError(path)
            checkpoint = args.output / "online.pt" if seed == 0 and method == "full" else None
            r = (
                frozen(cfg["task"], c)
                if method == "frozen"
                else run(cfg["task"], c, method, batch=cfg["batch"], checkpoint=checkpoint)
            )
            assert r["spent"] == c["budget"] == sum(e["shots"] for e in r["log"])
            assert (
                sum(e["shots"] for e in r["log"] if e["purpose"] == "final")
                == r["final"]
                == c["budget"] // 10
            )
            with gzip.open(path, "wt", encoding="utf8") as f:
                json.dump(r, f, allow_nan=False)
            print(seed, method, round(r["loss"], 4), round(r["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
