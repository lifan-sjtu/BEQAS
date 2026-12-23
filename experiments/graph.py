"""Diagonal binary objectives. Exact enumeration runs only after confirmation."""
import json
import sys
import time
from pathlib import Path
from itertools import product

import numpy as np
from beqas.budget import BudgetLedger
from experiments.synthesis import SINGLE, TWO, simulate, resources, state


def model(kind, n, graph):
    if kind not in ("maxcut","mis","cover") or not 2 <= n <= 8:
        raise ValueError("不支持的任务或顶点数")
    linear = [0.]*n if kind=="maxcut" else [1. if kind=="mis" else -1.]*n
    offset, pairs, edges = 0., {}, []
    for line in graph.strip().splitlines():
        if not line.strip():
            continue
        a,b,*rest = line.split()
        i,j = sorted((int(a),int(b)))
        w = float(rest[0]) if rest else 1.
        if (not 0<=i<j<n or len(rest)>1 or (i,j) in pairs or not 0<w<=1e6
                or (kind!="maxcut" and w!=1)):
            raise ValueError("检查边编号、重复边和正权重。独立集、顶点覆盖仅支持单位权")
        edges.append((i,j,w))
        if kind=="maxcut":
            linear[i]+=w
            linear[j]+=w
            pairs[i,j]=-2*w
        else:
            pairs[i,j]=-2.
            if kind=="cover":
                offset-=2
                linear[i]+=2
                linear[j]+=2
    if not edges:
        raise ValueError("请填写问题边")
    # Substitute x=(1-Z)/2. Both polynomials are maximized.
    z = [-v/2 for v in linear]
    constant = offset+sum(linear)/2
    for (i,j),v in pairs.items():
        constant+=v/4
        z[i]-=v/4
        z[j]-=v/4
    def terms(c,l,p):
        return [[c],*[[v,i] for i,v in enumerate(l) if v],*[[v,i,j] for (i,j),v in p.items()]]
    return edges, terms(offset,linear,pairs), terms(constant,z,{ij:v/4 for ij,v in pairs.items()})


def score(bits, terms):
    return sum(v for v,*indices in terms if all(bits[i]=="1" for i in indices))


def decode(bits,kind,edges):
    if kind=="maxcut":
        return sum(w for i,j,w in edges if bits[i]!=bits[j]) if "0" in bits and "1" in bits else None
    forbidden = "1" if kind=="mis" else "0"
    return None if any(bits[i]==bits[j]==forbidden for i,j,_ in edges) else bits.count("1")


def solve(c):
    start = time.perf_counter()
    n, budget, depth, limit, seed = (int(c[k]) for k in ("n","budget","depth","limit","seed"))
    kind = c["kind"]
    if "task" in c:
        from experiments.tasks import compile_task
        edges,qubo,ising = compile_task(c["task"])
    else:
        edges,qubo,ising = model(kind,n,c["graph"])
    names = sorted(set(c["gates"]))
    links = sorted(set(tuple(e) for e in c["edges"]))
    if not (500<=budget<=1000000 and 1<=depth<=64 and 0<=limit<=256 and 0<=seed<=999999
            and set(names)<=SINGLE|TWO and all(type(a)==type(b)==int and 0<=a<n and 0<=b<n and a!=b for a,b in links)):
        raise ValueError("请核对预算、门集及硬件连接")
    names = [g for g in names if g in SINGLE or (links and limit)]
    if not set(names)&{"rx","ry","x","y","h"}:
        raise ValueError("当前门集无法改变全零态的测量结果")
    rng = np.random.default_rng(seed)
    initial = state(c.get("initial","zero"),n)
    ledger = BudgetLedger(budget,budget//10)
    trace, pool, samples = [], {}, {}
    batch = 128 if budget>=5000 else 32

    def sample(gates,shots,phase):
        v = simulate(n, initial, gates)
        probs = abs(v)**2
        key = str(ledger.spent)
        ledger.reserve(key,shots,phase=phase,purpose="Z")
        try:
            counts = rng.multinomial(shots,probs/probs.sum())
        finally:
            ledger.commit(key,shots)
        return {format(i,f"0{n}b"):int(k) for i,k in enumerate(counts) if k}

    def rank(g):
        value,total = pool[g]
        return (-value/total,len(g),resources(g,n))

    def evaluate(g):
        d,k = resources(g,n)
        if d>depth or k>limit or ledger.remaining_search<batch:
            return False
        counts = sample(g,batch,"search")
        value,total = pool.get(g,(0,0))
        for bits,count in counts.items():
            samples.setdefault(bits,score(bits,qubo))
            value += samples[bits]*count
        pool[g] = value,total+batch
        best = min(pool,key=rank)
        trace.append([ledger.spent,-rank(best)[0]])
        return True

    evaluate(())
    pi = float(np.pi)
    rot = next((g for g in ("ry","rx") if g in names),None)
    if "h" in names:
        evaluate(tuple(("h",q,None) for q in range(n)))
    if rot:
        evaluate(tuple((rot,q,pi/2) for q in range(n)))
    # Variable-length elitist search with continuous and discrete angle mutations.
    while ledger.remaining_search>=batch:
        elite = sorted(pool,key=rank)[:8]
        parent = elite[0] if rng.random()<.65 else elite[int(rng.integers(len(elite)))]
        g = list(parent)
        pos = int(rng.integers(len(g)+1))
        name = str(rng.choice(names))
        if rot and rng.random()<.32:
            name = rot
        if name in TWO:
            gate = name,*links[int(rng.integers(len(links)))]
        else:
            angle = float(rng.choice([pi,pi/2,-pi/2,rng.uniform(-pi,pi)]))
            gate = name,int(rng.integers(n)),angle if name.startswith("r") else None
        if pos<len(g) and rng.random()<.6:
            if rng.random()<.3:
                g.pop(pos)
            elif g[pos][0].startswith("r") and rng.random()<.65:
                a,q,t = g[pos]
                g[pos] = a,q,float(rng.choice([pi,0,t+rng.normal(0,.4)]))
            else:
                g[pos]=gate
        else:
            g.insert(pos,gate)
        if not evaluate(tuple(g)):
            evaluate(parent)
    best = min(pool,key=rank)
    final = ledger.remaining_final
    counts = sample(best,final,"final")
    # Independent classical verification; never feed these scores to the search.
    values = {}
    for bits in map("".join,product("01",repeat=n)):
        v = score(bits,qubo) if kind=="binary" else decode(bits,kind,edges)
        if v is not None:
            values[bits] = v
    optimum = (min if kind=="cover" else max)(values.values())
    valid = [b for b in counts if b in values]
    chosen = max(valid,key=lambda b: (values[b]*(-1 if kind=="cover" else 1),counts[b]),default=None)
    hits = sum(counts[b] for b in valid if np.isclose(values[b],optimum,rtol=1e-12,atol=0))
    d,k = resources(best,n)
    qasm = ["OPENQASM 2.0;",'include "qelib1.inc";',f"qreg q[{n}];",f"creg c[{n}];"]
    if "initial" in c:
        qasm.append("// Supplied input q0 first: "+c["initial"])
    for name,a,b in best:
        op = f"{name}({b})" if name.startswith("r") else name
        qasm.append(f"{op} q[{a}]" + (f",q[{b}]" if name in TWO else "") + ";")
    qasm.append("measure q -> c;")
    return dict(config=c,edges=edges,qubo=qubo,ising=ising,gates=best,depth=d,two=k,spent=ledger.spent,
                final=final,counts=counts,trace=trace,bits=chosen,value=values.get(chosen),optimum=optimum,
                probability=hits/final,feasible=sum(counts[b] for b in valid)/final,
                mean=sum(score(b,qubo)*v for b,v in counts.items())/final,
                seconds=time.perf_counter()-start,qasm="\n".join(qasm)), ledger


if __name__=="__main__":
    folder = Path(sys.argv[1])
    try:
        result, ledger = solve(json.load(sys.stdin))
    except (ValueError,KeyError,TypeError,OverflowError):
        sys.exit(2)
    folder.mkdir(parents=True)
    ledger.write_csv(folder/"budget.csv")
    (folder/"design.qasm").write_text(result["qasm"],encoding="utf8")
    (folder/"design.json").write_text(json.dumps(result),encoding="utf8")
