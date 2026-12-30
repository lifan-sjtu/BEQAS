"""One maximization loop for all sampled objectives. No model or exact oracle."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from beqas.budget import BudgetLedger
from beqas.quantum import allocate_shots, spsa_learning_rates, spsa_update

from .annealing import choose_parent
from .objective import Objective


SPSA_A = 0.09
SPSA_C = 0.18


@dataclass
class Stream:
    circuit: tuple
    index: int
    counts: dict
    score: float = 0.
    radius: float = math.inf


def search(objective: Objective, cfg, starts, mutate):
    if cfg.get("method") == "V5":
        from .pareto import run
        return run(objective, cfg, starts, mutate)
    rng = np.random.default_rng(cfg["seed"])
    groups = objective.groups
    ledger = BudgetLedger(cfg["budget"], cfg["budget"]//10)
    batch = 32*len(groups)
    steps = cfg.get("steps",1)
    use_qa = cfg.get("method", "M2") == "V4"
    serial = 0
    trace, events, pool = [], [], []

    def measure(circuit, purpose, stream=None):
        nonlocal serial
        final = purpose=="final"
        total = ledger.remaining_final if final else batch
        if stream is None:
            serial += 1
            stream = Stream(circuit,serial,{g.group_id:Counter() for g in groups})
        elif circuit!=stream.circuit or final:
            raise ValueError("stream mismatch")
        refine = purpose=="refine"
        prior = objective.summarize(stream.counts)[1] if refine else None
        allocation = allocate_shots(groups,total,stats=prior,variance_aware=refine,minimum=2)
        for group in groups:
            shots = allocation[group.group_id]
            request = str(ledger.spent)
            ledger.reserve(request,shots,phase="final" if final else "search",purpose=purpose)
            try:
                counts = objective.sample(circuit,group,shots,rng)
                if sum(counts.values())!=shots:
                    raise ValueError("shot mismatch")
            except Exception:
                ledger.commit(request)
                raise
            ledger.commit(request,shots)
            stream.counts[group.group_id].update(counts)
        stream.score, stats = objective.summarize(stream.counts)
        # Simultaneous Hoeffding bounds for linear scores. Nonlinear objectives
        # supply their own bound in terms of the empirical distribution.
        delta = .05*36/(math.pi**4*stream.index**2*len(groups))
        stream.radius = 0.
        for g in groups:
            s = stats[g.group_id].shots
            stream.radius += objective.radius(g,s,delta/s**2)
        events.append(dict(stream=stream.index,purpose=purpose,allocation=allocation,
                           score=stream.score,radius=stream.radius,spent=ledger.spent))
        return stream

    def optimize(circuit):
        ix = [i for i,g in enumerate(circuit) if g[0].startswith("r")]
        if not ix:
            return circuit
        theta = np.array([circuit[i][2] for i in ix],dtype=float)

        def bind(values):
            gates = list(circuit)
            for i,v in zip(ix,values):
                gates[i] = (*gates[i][:2],float(v))
            return tuple(gates)

        for k in range(1,steps+1):
            a_k, c_k = spsa_learning_rates(k, a=SPSA_A, c=SPSA_C, offset=0)
            delta = rng.choice(np.array([-1., 1.]), size=len(ix))
            plus = measure(bind(theta+c_k*delta),"spsa+")
            plus_event = events[-1]
            minus = measure(bind(theta-c_k*delta),"spsa-")
            minus_event = events[-1]
            difference = plus.score - minus.score
            theta, gradient = spsa_update(
                theta, difference, delta, a_k=a_k, c_k=c_k, maximize=True
            )
            for event, role in ((plus_event, "plus"), (minus_event, "minus")):
                event.update(
                    spsa_step=k,
                    spsa_role=role,
                    spsa_difference=float(difference),
                    spsa_gain=float(a_k),
                    spsa_perturbation=float(c_k),
                    gradient_norm=float(np.linalg.norm(gradient)),
                )
        return bind(theta)

    def order(x):
        return -x.score,len(x.circuit)

    def keep(candidate):
        pool.append(candidate)
        pool.sort(key=order)
        del pool[8:]
        trace.append([ledger.spent,pool[0].score])

    full = (1+2*steps)*batch
    if ledger.remaining_search<full or ledger.remaining_final<2*len(groups):
        raise ValueError("预算不足以完成一轮 SPSA 和独立复测")
    for g in starts:
        if pool and ledger.remaining_search<full+batch:
            break
        keep(measure(g,"initial"))
    while ledger.remaining_search>=full:
        if use_qa:
            rank, probability = choose_parent(pool, rng)
            parent = pool[rank]
        else:
            parent = pool[int(rng.integers(min(4,len(pool))))]
        child = measure(optimize(mutate(parent.circuit,rng)),"screen")
        child_event = events[-1]
        if use_qa:
            child_event.update(qa_rank=rank + 1, qa_probability=probability,
                               qa_pool_size=len(pool), parent_stream=parent.index)
        leader = pool[0]
        for _ in range(2):
            if abs(child.score-leader.score)>child.radius+leader.radius or ledger.remaining_search<batch:
                break
            # Refine the less certain member. Recompute its rank before the next contest.
            chosen = max((child,leader),key=lambda x:x.radius)
            measure(chosen.circuit,"refine",chosen)
            pool.sort(key=order)
            leader = pool[0]
        if child.score+child.radius < leader.score-leader.radius:
            child_event["decision"] = "eliminated"
            trace.append([ledger.spent,leader.score])
        else:
            child_event["decision"] = "ranking"
            keep(child)
    while ledger.remaining_search>=batch:
        measure(pool[0].circuit,"refine",pool[0])
        pool.sort(key=order)
        trace.append([ledger.spent,pool[0].score])
    frozen = pool[0].circuit
    confirmation = measure(frozen,"final")
    return confirmation,ledger,trace,events
