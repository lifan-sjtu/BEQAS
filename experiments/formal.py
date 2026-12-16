import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

root = Path("results/formal")
methods = "B0 B1 B2 M1 M2 A1".split()


def execute(job):
    n, seed, m = job
    out = root / f"n{n}_{m}_{seed}"
    from experiments.run import main
    sys.argv = ["run", "--config", f"configs/ising{n}.yaml", "--seed", str(seed),
                "--method", m, "--output", str(out)]
    main(defer=True)
    return out


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    root.mkdir(parents=True, exist_ok=False)
    jobs = [(n, s, m) for s in range(10) for n in (4, 6) for m in methods]
    with ProcessPoolExecutor(5) as pool:
        for path in pool.map(execute, jobs):
            print(path, flush=True)
