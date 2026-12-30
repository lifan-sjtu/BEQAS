"""Paired CPU benchmark. Offline expectations never feed back into search."""
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiments.device import Device
from beqas.search.unified import search

OUT = Path("docs/v51")
METHODS = ["V4","V5","fixed","generic","large","digital","blind","unpruned","adaptive"]


def case(args):
    n, task, budget, seed, method = args
    edges = [[i,i+1] for i in range(n-1)]
    if task!="chain":
        ring = edges+[[0,n-1]]
        if task=="weighted":
            ring += [[i,i+2] for i in range(0,n-2,2)]
        weights = [1 if task=="cut" else 1+(i*7%5)/4 for i in range(len(ring))]
        terms = [[-.5*w,"".join("Z" if i in edge else "I" for i in range(n))] for edge,w in zip(ring,weights)]
        objective = dict(type="hamiltonian",direction="max",offset=sum(weights)/2,terms=terms)
    else:
        # Alternating product rotations followed by a continuously weighted ZZ chain.
        bits = np.array([[int(b) for b in format(i,f"0{n}b")] for i in range(2**n)])
        angles = np.where(np.arange(n)%2,1.1,1.7)
        amp = np.prod(np.where(bits,np.sin(angles/2),np.cos(angles/2)),axis=1)
        phase = np.sum((1-2*bits[:,:-1])*(1-2*bits[:,1:]),axis=1)
        target = " ".join(map(str,amp*np.exp(-.35j*phase)))
        objective = dict(type="state",target=target)
    obj = Device(dict(version=2,n_qubits=n,objective=objective))
    cfg = dict(n=n,initial="zero",depth=14,limit=16,seed=seed,budget=budget,
               gates=["ry","rz","cx","h"],edges=edges+[e[::-1] for e in edges],
               method=method if method in ("M2","V4") else "V5", ablation=method,
               profile="guadalupe",adaptive=method not in ("V4","V5"))
    result, ledger, trace, events = search(obj,cfg,*obj.space(cfg))
    assert ledger.spent==budget and ledger.spent_final==budget//10
    g = result.circuit
    if task!="chain":
        x = np.arange(2**n)
        cuts = sum(w*(((x>>(n-1-a))^(x>>(n-1-b)))&1) for (a,b),w in zip(ring,weights))
    def quality(noisy):
        p = obj.probabilities(g,obj.groups[0],noisy)
        if task=="chain":
            return p[0]
        return float(p @ cuts / cuts.max())
    ideal, noisy = quality(False), quality(True)
    obj.stress = 2.
    stressed = quality(True)
    return dict(stressed=stressed,local=obj.local,invisible=obj.invisible,
                screens=sum(e["purpose"]=="screen" for e in events),
                n=n,task=task,budget=budget,seed=seed,method=method,ideal=ideal,noisy=noisy,
                drop=ideal-noisy,spent=ledger.spent,analog_trials=obj.analog,removed=obj.removed,
                **obj.cost(g),gates=repr(g))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    jobs = itertools.product([4,6,8],["cut","weighted","chain"],[1280,3840,7680],range(10),METHODS)
    with ProcessPoolExecutor(6) as pool, (OUT/"runs.csv").open("w",newline="") as f:
        for i,row in enumerate(pool.map(case,jobs)):
            if not i:
                writer = csv.DictWriter(f,row.keys(),lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            if i%90==89:
                f.flush()
                print(i+1,flush=True)
