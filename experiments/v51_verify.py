"""Independently replay saved digital circuits with DeepQuantum (no search)."""
import ast
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiments.synthesis import simulate, resources, state

@lru_cache(None)
def vector(n,gates):
    return simulate(n,state("zero",n),gates)


@lru_cache(None)
def reference(n,task):
    bits = [[int(x) for x in format(i,f"0{n}b")] for i in range(2**n)]
    edges = [(i,i+1) for i in range(n-1)]
    if task=="chain":
        preparation = [("ry",i,1.1 if i%2 else 1.7) for i in range(n)]
        for a,b in edges:
            preparation.extend([("cx",a,b),("rz",b,.7),("cx",a,b)])
        return vector(n,tuple(preparation))
    edges.append((0,n-1))
    if task=="weighted":
        edges.extend((i,i+2) for i in range(0,n-2,2))
    values = np.array([sum((1 if task=="cut" else 1+(7*k%5)/4)
                           for k,(a,b) in enumerate(edges) if x[a]!=x[b]) for x in bits])
    return values/values.max()


root = Path("docs/v51")
errors = []
with (root/"runs.csv").open() as f:
    for r in csv.DictReader(f):
        gates = ast.literal_eval(r["gates"])
        n = int(r["n"])
        assert resources(gates,n)==(int(r["depth"]),int(r["two"]))
        assert all(name in ("cx","h","ry","rz") and 0<=a<n and
                   (name!="cx" or (0<=b<n and abs(a-b)==1)) for name,a,b in gates)
        v = vector(n,gates)
        ref = reference(n,r["task"])
        quality = abs(np.vdot(ref,v))**2 if r["task"]=="chain" else np.dot(abs(v)**2,ref)
        errors.append(abs(quality-float(r["ideal"])))
assert len(errors)==2430 and max(errors)<1e-5
print(f"DeepQuantum replay: {len(errors)} circuits; max absolute score error {max(errors):.9g}")
