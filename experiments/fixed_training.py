"""One-parameter -XX-ZZ benchmark. No reference values fed to training."""
import csv
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from experiments.objectives import SampledObjective
from beqas.optimization import Trial, ParameterOptimizer
from beqas.search.meter import Meter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research"


def fixed(method, seed):
    obj = SampledObjective(json.loads((ROOT / "examples/pauli/task.json").read_bytes()))
    obj.space(dict(initial="00", gates=["ry", "cx"], edges=[[0, 1]], limit=1, depth=2))
    m = Meter(obj, 10000, seed, 200)
    t = Trial.create([("ry", 0, 0.0), ("cx", 0, 1)])
    opt = ParameterOptimizer(method)
    for k in range(15):
        opt.step(t, m, m.actions, stage="trial" if k < 3 else "extend" if k < 12 else "tune")
        m.assess(t)
    m.assess(t, "final")
    assert m.ledger.spent == 10000
    return t, m.log


if __name__ == "__main__":
    with (OUT / "fixed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "shots", "error", "se", "gradient", "angle_after_training"])
        for method in ("reset", "spsa", "adam"):
            ys = []
            for seed in range(10):
                trial, log = fixed(method, seed)
                rows = trial.losses
                for i, (shots, loss, se) in enumerate(rows):
                    w.writerow(
                        [
                            method,
                            seed,
                            shots,
                            loss + 2,
                            se,
                            trial.gradients[i]["gradient"]["0.0"] if i < 15 else "",
                            trial.circuit[0][2] if i == 15 else "",
                        ]
                    )
                ys.append([loss + 2 for _, loss, _ in rows])
            y = np.array(ys)
            print(method, y[:, -1].mean(), y[:, -1].std(ddof=1))
            plt.plot([r[0] for r in rows], y.mean(0), label=method)
    plt.xlabel("Cumulative shots (last point: independent verification)")
    plt.ylabel("Mean sampled energy error")
    plt.legend()
    plt.savefig(OUT / "fixed.png", bbox_inches="tight")
