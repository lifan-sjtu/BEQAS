"""Finite-shot pure-state synthesis for the local studio."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from beqas.budget import BudgetLedger
from beqas.circuits.operator_pool import (
    count_resources,
    gate_angle,
    gate_wires,
)

SINGLE = {"h", "x", "y", "z", "s", "t", "rx", "ry", "rz"}
TWO = {"cx", "cz", "swap"}


def state(spec, n):
    v = np.zeros(2**n, complex)
    s = spec.strip()
    if s == "zero":
        v[0] = 1
    elif s == "plus":
        v[:] = 1
    elif s == "ghz":
        v[[0,-1]] = 1
    elif s == "w":
        v[2**np.arange(n)] = 1
    elif len(s) == n and set(s) <= set("01"):
        v[int(s, 2)] = 1
    else:
        v = np.array([complex(x.replace("i","j")) for x in s.replace(",", " ").split()])
    norm = np.linalg.norm(v)
    if len(v) != 2**n or not np.isfinite(norm) or norm <= 0:
        raise ValueError("state")
    return v / norm


def simulate(n, initial, gates):
    import deepquantum as dq
    import torch
    with torch.no_grad():
        circuit = dq.QubitCircuit(n, init_state=torch.tensor(initial, dtype=torch.cfloat))
        for gate in gates:
            name = gate[0]
            wires = gate_wires(gate)
            angle = gate_angle(gate)
            if name == "swap":
                circuit.swap(list(wires))
            elif name in TWO:
                getattr(circuit, name)(wires[0], wires[1])
            elif name in ("rxx", "ryy", "rzz"):
                getattr(circuit, name)(list(wires), angle)
            elif angle is not None:
                getattr(circuit, name)(wires[0], angle)
            else:
                getattr(circuit, name)(wires[0])
        v = circuit().reshape(-1).numpy().astype(complex)
        return v / np.linalg.norm(v)


def resources(gates, n, native=None):
    """Depth and two-qubit count after lowering modules not native to ``native``."""
    return count_resources(gates, n, native=native)


def solve(cfg):
    start = time.perf_counter()
    n, budget, depth, limit, seed = (int(cfg[k]) for k in ("n","budget","depth","limit","seed"))
    if not (2<=n<=8 and 500<=budget<=1000000 and 1<=depth<=64 and 0<=limit<=256 and 0<=seed<=999999):
        raise ValueError("range")
    initial, target = (state(cfg[k], n) for k in ("initial","target"))
    names = sorted(set(cfg["gates"]))
    edges = sorted(set(tuple(e) for e in cfg["edges"]))
    if not names or not set(names) <= SINGLE | TWO or any(
            type(a)!=int or type(b)!=int or not 0<=a<n or not 0<=b<n or a==b for a,b in edges):
        raise ValueError("space")
    choices = [g for g in names if g in SINGLE or (edges and limit)]
    if not choices:
        raise ValueError("space")
    rng = np.random.default_rng(seed)
    ledger = BudgetLedger(budget, budget//10)
    trace, pool = [], {}
    batch = 64

    def measure(gates, shots, phase):
        key = str(ledger.spent)
        ledger.reserve(key, shots, phase=phase, purpose="target_projection")
        try:
            v = simulate(n, initial, gates)
            hits = rng.binomial(shots, min(1., abs(np.vdot(target,v))**2))
        except Exception:
            ledger.commit(key)
            raise
        ledger.commit(key, shots)
        return hits

    def rank(g):
        hits, count = pool[g]
        return (-hits/count, len(g), resources(g,n))

    def evaluate(g):
        d, k = resources(g,n)
        if d>depth or k>limit or ledger.remaining_search<batch:
            return
        hits, total = pool.get(g,(0,0))
        pool[g] = hits+measure(g,batch,"search"), total+batch
        best = min(pool,key=rank)
        trace.append([ledger.spent, pool[best][0]/pool[best][1], best])

    evaluate(())
    # Seed simple product states and directed GHZ trees without scoring exact overlaps.
    prep = "h" if "h" in choices else "ry" if "ry" in choices else None
    if prep:
        layer = tuple((prep,q,None if prep=="h" else math.pi/2) for q in range(n))
        evaluate(layer)
        if "cx" in choices:
            for root in range(n):
                tree = [layer[root]]
                seen = {root}
                for _ in range(n-1):
                    link = next(((a,b) for a,b in edges if a in seen and b not in seen),None)
                    if not link:
                        break
                    seen.add(link[1])
                    tree.append(("cx",*link))
                evaluate(tuple(tree))
    if "x" in choices:
        mask = int(np.argmax(abs(initial))) ^ int(np.argmax(abs(target)))
        evaluate(tuple(("x",q,None) for q in range(n) if mask & (1<<(n-q-1))))
    while ledger.remaining_search>=batch:
        elite = sorted(pool,key=rank)[:6]
        if len(trace)%5==0:
            evaluate(elite[0])
            continue
        g = list(elite[int(rng.integers(len(elite)))])
        i = int(rng.integers(len(g)+1))
        name = str(rng.choice(choices))
        if name in TWO:
            gate = (name,*edges[int(rng.integers(len(edges)))])
        else:
            angle = float(rng.choice([math.pi/2,-math.pi/2,math.pi,rng.uniform(-math.pi,math.pi)]))
            gate = (name,int(rng.integers(n)),angle if name.startswith("r") else None)
        if i<len(g) and rng.random()<.55:
            if rng.random()<.25:
                g.pop(i)
            elif g[i][0].startswith("r") and rng.random()<.6:
                g[i] = (*g[i][:2],g[i][2]+float(rng.normal(0,.25)))
            else:
                g[i] = gate
        else:
            g.insert(i,gate)
        before = len(trace)
        evaluate(tuple(g))
        if before==len(trace):
            evaluate(elite[0])
    best = min(pool,key=rank)
    shots = ledger.remaining_final
    confirmed = measure(best, shots, "final")/shots
    output = simulate(n, initial, best)
    fidelity = min(1., float(abs(np.vdot(target,output))**2))
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];",
             "// Input state supplied separately, q[0] is leftmost in studio vectors."]
    for gate in best:
        name = gate[0]
        wires = gate_wires(gate)
        angle = gate_angle(gate)
        op = f"{name}({float(angle):.17g})" if angle is not None else name
        if len(wires) == 2:
            lines.append(f"{op} q[{wires[0]}],q[{wires[1]}];")
        else:
            lines.append(f"{op} q[{wires[0]}];")
    d,k = resources(best,n,names)
    return dict(config=cfg, gates=best, trace=trace, fidelity=fidelity, confirmed=confirmed,
                depth=d, two=k, spent=ledger.spent, final=shots, candidates=len(pool),
                seconds=time.perf_counter()-start, qasm="\n".join(lines),
                vectors=[[[x.real,x.imag] for x in v] for v in (initial,target,output)]), ledger


if __name__=="__main__":
    folder = Path(sys.argv[1])
    try:
        data, ledger = solve(json.load(sys.stdin))
    except (ValueError,KeyError,TypeError,OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    folder.mkdir(parents=True)
    ledger.write_csv(folder/"budget.csv")
    (folder/"design.qasm").write_text(data["qasm"],encoding="utf8")
    (folder/"design.json").write_text(json.dumps(data),encoding="utf8")
