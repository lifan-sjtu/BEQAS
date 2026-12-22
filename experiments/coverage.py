"""Small compatibility suite and isolated differentiable oracle."""
import gzip
import json
import math
from pathlib import Path
import deepquantum as dq
import torch
from experiments.joint import run


def oracle(theta):
    # Offline only. H = -XX - ZZ, exact gradient = -cos(theta).
    x = torch.tensor([theta], dtype=torch.float32, requires_grad=True)
    circuit = dq.QubitCircuit(2)
    circuit.ry(0, inputs=x)
    circuit.cx(0, 1)
    v = circuit().reshape(-1)
    energy = -(v.conj() @ v.flip(0)).real - (v.abs().square() * torch.tensor([1, -1, -1, 1])).sum()
    return float(energy.detach()), float(torch.autograd.grad(energy, x)[0].item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = Path("docs/research/coverage")
    out.mkdir(exist_ok=True)
    checks = []
    for angle in (0.0, 0.3, 1.0, 2.0):
        e, g = oracle(angle)
        assert abs(e + 1 + math.sin(angle)) < 1e-5 and abs(g + math.cos(angle)) < 1e-5
        checks.append([angle, e, g])
    (out / "oracle.json").write_text(json.dumps(checks))
    base = json.loads(Path("configs/research.json").read_bytes())["settings"]
    for name in ("maxcut6", "distribution", "w", "cluster"):
        if name in ("w", "cluster"):
            # Linear graph state phases (-1)^(x0*x1+x1*x2).
            target = "w" if name == "w" else "1 1 1 -1 1 1 -1 1"
            task = dict(version=2, n_qubits=3, objective=dict(type="state", target=target))
            settings = base
        else:
            task, settings = [
                json.loads(Path("examples", name, k + ".json").read_bytes())
                for k in ("task", "resources")
            ]
        for seed in range(5):
            c = dict(settings, seed=seed, budget=2560)
            r = run(task, c, batch=128)
            assert r["spent"] == 2560
            r.update(task=task, settings=c)
            with gzip.open(out / f"{name}-{seed}.json.gz", "wt") as f:
                json.dump(r, f, allow_nan=False)
            print(name, seed, r["value"], flush=True)
