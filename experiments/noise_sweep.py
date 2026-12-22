"""Small robustness study. Each nonzero strength trains and verifies in-channel."""
import gzip
import json
from pathlib import Path
import torch
from experiments.noisy import Channels, compile_native
from experiments.joint import run
from experiments.tasks import configuration


def suite(cfg):
    yield "ising", cfg["task"]
    terms = [[1, p] for p in ("XXI", "YYI", "ZZI", "IXX", "IYY", "IZZ")]
    yield "heisenberg", dict(
        version=2,
        n_qubits=3,
        objective=dict(type="hamiltonian", direction="min", terms=terms, offset=0),
    )
    yield "ghz", dict(version=2, n_qubits=3, objective=dict(type="state", target="ghz"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/research.json").read_bytes())
    out = Path("docs/research/noise")
    out.mkdir(exist_ok=True)
    blind = Path("docs/research/blind")
    blind.mkdir(exist_ok=True)
    for seed in range(5):
        c = dict(cfg["settings"], seed=seed, budget=2560)
        for name, task in suite(cfg):
            for strength in (0, 0.005, 0.02):
                obj = Channels(task, strength)
                r = run(task, c, batch=128, objective=obj)
                _, d, k = compile_native(r["candidate"]["circuit"], configuration(task, c))
                assert r["spent"] == 2560 and (d, k) == (r["depth"], r["two"])
                r.update(strength=strength, task=name, compiled_depth=d, compiled_two=k)
                with gzip.open(out / f"{name}-{seed}-{strength}.json.gz", "wt") as f:
                    json.dump(r, f, allow_nan=False)
                if strength:
                    control = run(task, c, batch=128, verification=Channels(task, strength))
                    assert control["spent"] == r["spent"]
                    control.update(strength=strength, task=name)
                    with gzip.open(blind / f"{name}-{seed}-{strength}.json.gz", "wt") as f:
                        json.dump(control, f, allow_nan=False)
                print(name, seed, strength, r["value"], flush=True)
