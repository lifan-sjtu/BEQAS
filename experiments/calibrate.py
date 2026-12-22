"""Training and validation never open test outputs."""
import gzip
import json
import numpy as np
import torch
from experiments.matrix import CFG, ROOT, problem, constraints, Kernel, check
from experiments.adaptive import LOCK, solve


def calibrate():
    torch.set_num_threads(1)
    prior = None
    scores = {}
    count = 0
    for split in ("train", "validation"):
        n = CFG[split + "_n"]
        folder = ROOT / split
        folder.mkdir(exist_ok=True, parents=True)
        for threshold in [1.0] if split == "train" else [0.5, 1.0, 1.5]:
            losses = []
            for seed in CFG[split + "_seeds"]:
                for name in CFG["tasks"]:
                    obj = Kernel(problem(name, n))
                    c = constraints(n, 10240, seed)
                    r = solve(obj, c, 256, "v2", prior, threshold, training=True)
                    check(r, 10240)
                    if split == "train":
                        prior = r["posterior"]
                    scale = sum(g.bound for g in obj.groups)
                    losses.append(r["loss"] / scale)
                    count += 1
                    with gzip.open(folder / f"{name}-{seed}-{threshold}.json.gz", "wt") as f:
                        json.dump(r, f, allow_nan=False)
            if split == "validation":
                scores[str(threshold)] = float(np.mean(losses))
            print(split, threshold, np.mean(losses), flush=True)
    decision = dict(
        prior=prior,
        threshold=float(min(scores, key=scores.get)),
        scores=scores,
        calibration_shots=count * 10240,
    )
    LOCK.write_text(json.dumps(decision, indent=2))


if __name__ == "__main__":
    calibrate()
