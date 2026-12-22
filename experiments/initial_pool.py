"""Post hoc initial-pool sensitivity study. Never used for calibration."""
from experiments.matrix import CFG, problem, constraints, Kernel, check, ROOT
from experiments.adaptive import solve
import torch
from itertools import product
import json
import lzma

if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in CFG["sizes"]:
        path = ROOT / f"pool-{n}.xz"
        with lzma.open(path, "wt", preset=1) as file:
            for name, b, method, seed in product(
                CFG["tasks"], [30720], ["v2", "static_v2"], CFG["seeds"]
            ):
                r = solve(
                    Kernel(problem(name, n)),
                    constraints(n, b, seed),
                    384,
                    method,
                    initial_pool=True,
                )
                check(r, b)
                r.update(n=n, task=name, budget=b, method=method)
                file.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        print(n, path, flush=True)
