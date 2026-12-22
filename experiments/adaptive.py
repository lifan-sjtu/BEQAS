"""Budgeted search v2. Never consults an exact target value during optimization."""
import json
import math
from time import perf_counter
from pathlib import Path
from dataclasses import asdict
import numpy as np

from beqas.learning import Bandit
from beqas.learning.scheduler import COST, Scheduler
from beqas.optimization import Trial, ParameterOptimizer
from beqas.search.meter import Meter
from experiments.joint import proposals
from experiments.formal_backend import Kernel
from experiments.synthesis import resources
from experiments.tasks import configuration

LOCK = Path("configs/calibrated_v2.json")


def solve(
    backend, c, batch, method, prior=None, threshold=None, training=False, initial_pool=False
):
    start = perf_counter()
    cfg = configuration(backend.task, c)
    n = backend.n
    verification = None
    if method == "blind":
        verification = backend
        verification.space(cfg)
        backend = Kernel(backend.task)
    starts, _ = backend.space(cfg)
    if not training:
        locked = json.loads(LOCK.read_bytes())
        prior = locked["prior"]
        threshold = locked["threshold"]
    scheduler = Scheduler(None if method == "cold" else prior)
    model = Bandit(c["seed"])
    rng, diagnostic = [np.random.default_rng([c["seed"], i]) for i in (113, 114)]
    meter = Meter(backend, c["budget"], c["seed"], batch, verification)
    ledger = meter.ledger
    opt = ParameterOptimizer("spsa")
    if initial_pool:
        candidates = [Trial.create(s, -i) for i, s in enumerate(starts)]
        observations = [meter.assess(t, "initial") for t in candidates]
        winner = min(range(len(starts)), key=lambda i: (observations[i][0], len(starts[i])))
        parent = candidates[winner]
        loss, se = observations[winner]
    else:
        parent = Trial.create(next(a for a in starts if a and a[0][0] == "ry"))
        loss, se = meter.assess(parent, "initial")
    scale = sum(g.bound for g in backend.groups)
    trace = [[ledger.spent, loss]]
    stale = probe_cost = 0
    history = []
    snr = None
    # Separate RNG streams stop extra diagnostic calls changing mutation draws.
    diagnostic_samples = np.random.default_rng([c["seed"], 115])
    while meter.can(4 * batch):
        uid = len(history) + 1
        before = ledger.spent
        d, k = resources(parent.circuit, n)
        choices = proposals(parent, cfg, uid, meter.actions, method == "no_memory")
        if not choices:
            break
        low = snr is not None and snr < threshold
        guard = low and stale >= 2 and method not in ("no_signal", "no_guard")
        available = ledger.remaining_search // batch
        arms = [a for a in COST if COST[a] <= available]
        if "train" not in choices and "train" in arms:
            arms.remove("train")
        if "probe" in arms and (
            not guard or not parent.params or probe_cost + 2 * batch > c["budget"] * 0.08
        ):
            arms.remove("probe")
        x = [
            1.0,
            n / 8,
            math.tanh(loss / scale),
            min(se / scale * 10, 1.0),
            min(stale / 4, 1.0),
            float(low),
            ledger.remaining_search / c["budget"],
            d / cfg["depth"],
        ]
        if method in ("static_v2", "no_budget"):
            arm = "explore"
            if method == "no_budget":
                if guard and "probe" in arms:
                    arm = "probe"
                elif stale >= 2 and "refine" in arms:
                    arm = "refine"
                elif not low and "train" in arms:
                    arm = "train"
            arm_probs = {arm: 1.0}
            predictions = {}
        else:
            arm, arm_probs, predictions = scheduler.choose(x, arms, rng)
        info = None
        if arm == "probe":
            key = str(diagnostic.choice(list(parent.params)))
            old = meter.rng
            meter.rng = diagnostic_samples
            try:
                pair = [
                    meter.measure(parent.uid, parent.bind({key: parent.params[key] + v}), "probe")
                    for v in (math.pi / 2, -math.pi / 2)
                ]
            finally:
                meter.rng = old
            probe_cost += 2 * batch
            deriv = (pair[0][0] - pair[1][0]) / 2
            err = math.hypot(pair[0][1], pair[1][1]) / 2
            ratio = abs(deriv) / (err + 1.0e-8)
            info = dict(gate=key, gradient=deriv, se=err, snr=ratio, cost=2 * batch)
            guard = ratio < threshold
        state = [
            d / cfg["depth"],
            len(parent.ids) / (n * cfg["depth"]),
            k / cfg["limit"],
            len(cfg["edges"]) / (n * (n - 1)),
            len(backend.groups) / n,
            loss / scale,
            se / scale,
            min(snr or 0, 10) / 10,
            min(stale / 5, 1.0),
            ledger.remaining_search / c["budget"],
        ]
        actions = list(choices)
        # Avoid deleting gates just because one local signal is weak.
        if guard:
            alternatives = [a for a in actions if a in ("add", "replace", "rewire")]
            if alternatives:
                actions = alternatives
        if arm == "train" and "train" in actions:
            actions = ["train"]
        if info and not guard:
            actions = ["train"]
        vector = None
        if method == "no_policy_v2":
            action = str(meter.actions.choice(actions))
            prob = {a: 1 / len(actions) for a in actions}
            prediction = None
        else:
            action, vector, prob, prediction = model.choose(state, actions)
        child = choices[action]
        fresh = [i for i in child.params if i not in parent.params]
        signals = []
        for j in range(3 if arm == "train" else 1):
            if not child.params:
                break
            active = fresh if j == 0 and fresh else None
            if info and not guard and j == 0:
                active = [info["gate"]]
            first = len(meter.log)
            opt.step(child, meter, meter.actions, active, "local" if active else "train")
            pair = [e for e in meter.log[first:] if "loss" in e]
            diff = abs(pair[0]["loss"] - pair[1]["loss"])
            signals.append(diff / (math.hypot(pair[0]["se"], pair[1]["se"]) + 1e-8))
        if method != "no_signal" and signals:
            snr = float(np.median(signals))
        remaining = COST[arm] * batch - (ledger.spent - before)
        assert remaining >= 2 * batch and remaining % 2 == 0
        # Equal fresh observations, including any shots saved by a parameterless child.
        pl, ps = meter.assess(parent, "parent", remaining // 2)
        cl, cs = meter.assess(child, "refine" if arm == "refine" else "screen", remaining // 2)
        used = ledger.spent - before
        assert used == COST[arm] * batch
        delta = pl - cl
        error = math.hypot(ps, cs)
        nd, nk = resources(child.circuit, n)
        accept = delta > 0 or (delta == 0 and len(child.ids) < len(parent.ids))
        reward = (delta - 0.25 * error) / scale * 4 * batch / used
        if method not in ("static_v2", "no_budget"):
            scheduler.feedback(arm, x, reward)
        gain = reward - 0.01 * (nd - d) - 0.02 * (nk - k)
        if vector is not None:
            model.update(vector, gain)
        history.append(
            dict(
                uid=uid,
                parent=parent.uid,
                arm=arm,
                arm_probs=arm_probs,
                predictions=predictions,
                context=x,
                action=action,
                probabilities=prob,
                prediction=prediction,
                cost=used,
                probe=info,
                guard=guard,
                accepted=accept,
                parent_loss=pl,
                child_loss=cl,
                se=error,
                snr=snr,
                reward=reward,
                structural_reward=gain,
                candidate=asdict(child),
            )
        )
        if accept:
            parent, loss, se = child, cl, cs
        else:
            loss, se = pl, ps
        stale = 0 if delta > error else stale + 1
        trace.append([ledger.spent, loss])
    if ledger.remaining_search >= 2 * len(backend.groups):
        v, _ = meter.assess(parent, "refine", ledger.remaining_search)
        trace.append([ledger.spent, v])
    value, error = meter.assess(parent, "final")
    d, k = resources(parent.circuit, n)
    result = dict(
        seed=c["seed"],
        loss=value,
        se=error,
        depth=d,
        two=k,
        spent=ledger.spent,
        final=ledger.spent_final,
        history=history,
        candidate=asdict(parent),
        trace=trace,
        learning_seconds=model.seconds + scheduler.seconds,
        seconds=perf_counter() - start,
        log=meter.log,
        probe_shots=probe_cost,
    )
    if training:
        result["posterior"] = scheduler.export()
    if initial_pool:
        result["initial_pool"] = starts
        result["winner"] = winner
    return result
