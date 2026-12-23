"""Costed samples. Search never receives a state vector."""
from time import perf_counter
import math
import numpy as np
from beqas.budget import BudgetLedger
from beqas.circuits.operator_pool import count_resources, gate_wires
from beqas.quantum import allocate_shots


class Meter:
    def __init__(self, obj, budget, seed, batch=200, verification=None):
        self.verification = verification if verification is not None else obj
        if self.verification.task != obj.task:
            raise ValueError("mismatched verification task")
        self.obj, self.kind, self.batch = obj, obj.kind, batch
        self.ledger = BudgetLedger(budget, budget // 10)
        self.rng, self.validation, self.actions = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
        ]
        self.log = []
        self.last_counts = {}
        self.closed = False
        self.prior = {}
        if min(batch, budget // 10) < 2 * len(obj.groups):
            raise ValueError("insufficient group budget")

    def can(self, cost):
        return not self.closed and self.ledger.can_reserve(cost, "search")

    def measure(self, uid, circuit, purpose, total=None):
        final = purpose == "final"
        ledger = self.ledger
        total = ledger.remaining_final if final else (self.batch if total is None else total)
        if self.closed or total < 2 * len(self.obj.groups) or (not final and not self.can(total)):
            raise ValueError("budget or freeze")
        self.closed = final
        prior = self.prior.get(circuit) if purpose == "refine" else None
        plan = allocate_shots(
            self.obj.groups, total, stats=prior, variance_aware=prior is not None, minimum=2
        )
        assert sum(plan.values()) == total
        counts = {}
        for group in self.obj.groups:
            gid = group.group_id
            shots = plan[gid]
            key = str(ledger.spent)
            ledger.reserve(key, shots, phase="final" if final else "search", purpose=purpose)
            start = perf_counter()
            try:
                backend = self.verification if final else self.obj
                counts[gid] = backend.sample(
                    circuit, group, shots, self.validation if final else self.rng
                )
                if sum(counts[gid].values()) != shots:
                    raise ValueError("shot mismatch")
            finally:
                ledger.commit(key, shots)
                self.log.append(
                    dict(
                        uid=uid,
                        purpose=purpose,
                        group=gid,
                        shots=shots,
                        remaining=ledger.remaining,
                        seconds=perf_counter() - start,
                        two_shots=shots * count_resources(
                            circuit,
                            getattr(self.obj, "n", 1)
                            if getattr(self.obj, "n", 1)
                            else (
                                max(
                                    (q for g in circuit for q in gate_wires(g)),
                                    default=-1,
                                )
                                + 1
                            ),
                            native=getattr(self.obj, "native_gates", None),
                            keep_identity=True,
                        )[1],
                    )
                )
        score, stats = self.obj.summarize(counts)
        self.last_counts = counts
        self.prior[circuit] = stats
        if self.kind == "state":
            se = math.sqrt(max(0.0, score * (1 - score)) / total)
        elif self.kind == "distribution":
            se = self.obj.radius(self.obj.groups[0], total, 0.05)
        else:
            se = math.sqrt(sum(v.sample_variance / v.shots for v in stats.values()))
        self.log[-1].update(loss=-score, se=se)
        return -score, se

    def assess(self, t, purpose="screen", total=None):
        loss, se = self.measure(t.uid, t.circuit, purpose, total)
        t.losses.append((self.ledger.spent, loss, se))
        return loss, se
