"""Finite-shot Pareto search with independent ideal/hardware streams."""
from collections import Counter
import numpy as np

from beqas.budget import BudgetLedger
from beqas.quantum import spsa_learning_rates, spsa_update
from .unified import Stream


def front(rows):
    # All three coordinates are maximized.
    points = np.array([[r["score"], -r["cost"], r["robust"]] for r in rows])
    return [r for r, p in zip(rows, points)
            if not np.any((points >= p).all(1) & (points > p).any(1))]


def rank(rows, slack):
    best = max(r["score"] for r in rows)
    return sorted(rows, key=lambda r: (r["score"] < best-slack,
                                       -r["robust"], r["cost"], -r["score"]))


def run(obj, cfg, starts, mutate):
    rng, verify = [np.random.default_rng(s) for s in np.random.SeedSequence(cfg["seed"]).spawn(2)]
    ledger = BudgetLedger(cfg["budget"], cfg["budget"]//10)
    events, trace, pool = [], [], []
    steps = cfg.get("steps", 1)
    small = obj.adaptive and obj.diagonal and obj.mode!="large"
    batch = (16 if small else 32)*len(obj.groups)
    mode = cfg.get("ablation", "full")
    scale = sum(g.bound for g in obj.groups) if obj.kind.endswith(("ising","hamiltonian")) else 1
    slack = cfg.get("slack", .02)*scale

    def measure(gates, purpose, noisy, total):
        final = purpose == "final"
        counts, alloc = {}, {}
        for i, group in enumerate(obj.groups):
            q, r = divmod(total, len(obj.groups))
            shots = alloc[group.group_id] = q + int(i < r)
            key = str(ledger.spent)
            ledger.reserve(key, shots, phase="final" if final else "search", purpose=purpose)
            sample = obj.draw(gates, group, shots, verify if final else rng, noisy)
            if sum(sample.values()) != shots:
                raise ValueError("invalid sample size")
            ledger.commit(key, shots)
            counts[group.group_id] = Counter(sample)
        score = obj.summarize(counts)[0]
        events.append(dict(stream=len(events)+1, purpose=purpose, noisy=noisy,
                           allocation=alloc, spent=ledger.spent, score=score))
        return Stream(gates, len(events), counts, score)

    def assess(gates, purpose, total=batch):
        a = measure(gates, purpose, False, total)
        b = measure(gates, "hardware", mode!="blind", total)
        return a, b

    def select(rows):
        if mode == "scalar":
            return sorted(rows, key=lambda r: -r["score"])[:8]
        return rank(front(rows), slack)[:12]

    def keep(gates, purpose):
        nonlocal pool
        ideal, hardware = assess(gates, purpose)
        old = next((x for x in pool if x["gates"] == gates), None)
        if old:
            pool.remove(old)
            for stream, key in [(ideal,"a"),(hardware,"b")]:
                for k in stream.counts:
                    stream.counts[k].update(old[key][k])
                stream.score = obj.summarize(stream.counts)[0]
        row = dict(gates=gates, score=ideal.score, robust=hardware.score,
                   a=ideal.counts, b=hardware.counts, **obj.cost(gates))
        pool = select(pool+[row])
        trace.append([ledger.spent, pool[0]["score"]])

    needed = 2*batch*(1+2*steps)
    if ledger.remaining_search < needed:
        raise ValueError("V5 预算不足")
    for gates in starts:
        if pool and ledger.remaining_search < needed+2*batch:
            break
        keep(gates,"initial")
    while ledger.remaining_search >= needed:
        parent = pool[int(rng.integers(min(4,len(pool))))]["gates"]
        child = obj.propose(parent, mutate, rng)
        indices = [i for i,g in enumerate(child) if g[0].startswith("r")]
        if indices and not obj.discrete:
            theta = np.array([child[i][2] for i in indices],float)
            def bind(values):
                result = list(child)
                for i,v in zip(indices,values):
                    result[i] = (*child[i][:2],float(v))
                return tuple(result)
            for k in range(1,steps+1):
                a,c = spsa_learning_rates(k,a=.09,c=.18,offset=0)
                delta = rng.choice([-1.,1.],len(theta))
                plus = assess(bind(theta+c*delta),"spsa+")
                minus = assess(bind(theta-c*delta),"spsa-")
                diff = sum(x.score-y.score for x,y in zip(plus,minus))/2
                for event in events[-4:]:
                    event.update(spsa_step=k, spsa_difference=float(diff),
                                 spsa_gain=float(a), spsa_perturbation=float(c))
                theta,_ = spsa_update(theta,diff,delta,a_k=a,c_k=c,maximize=True)
            child = bind(theta)
        keep(child,"screen")
    # Re-evaluate finalists with remaining search shots, before freezing.
    while ledger.remaining_search >= 2*batch:
        keep(pool[0]["gates"],"refine")
    frozen = pool[0]["gates"]
    final = measure(frozen,"final",True,ledger.remaining_final)
    final.archive = [{k:v for k,v in row.items() if k not in ("a","b")} for row in pool]
    return final, ledger, trace, events
