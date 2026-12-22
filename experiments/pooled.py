"""Paired v3 engine: shared physical edits and a recurring, deduplicated pool."""
from dataclasses import dataclass, asdict
from time import perf_counter
import math
import numpy as np
from beqas.learning import Bandit
from beqas.learning.scheduler import Scheduler, COST
from beqas.optimization import Trial, ParameterOptimizer
from beqas.search.meter import Meter
from experiments.joint import proposals
from experiments.synthesis import resources
from experiments.tasks import configuration

EDIT = ("add", "drop", "replace", "rewire", "train", "restart")


@dataclass
class Entry:
    trial: Trial
    loss: float
    se: float
    shots: int

    def merge(self, v, se, shots):
        total = self.shots + shots
        self.loss = (self.shots * self.loss + shots * v) / total
        self.se = math.hypot(self.shots * self.se, shots * se) / total
        self.shots = total

    def order(self):
        return self.loss + 0.5 * self.se, len(self.trial.ids), self.trial.uid


def insert(pool, item, capacity):
    same = next((e for e in pool if e.trial.circuit == item.trial.circuit), None)
    if same is None:
        pool.append(item)
    else:
        same.merge(item.loss, item.se, item.shots)
    pool.sort(key=Entry.order)
    del pool[capacity:]


def options(parent, cfg, uid, edit_rng, restart_rng, method):
    opts = proposals(parent, cfg, uid, edit_rng, reset=method != "inherit")
    if method != "no_restart" and "ry" in cfg["gates"]:
        # Same discrete product-state restart primitive as the original search.
        flips = [("ry", q, math.pi) for q in range(cfg["n"]) if restart_rng.random() < 0.5]
        if tuple(flips) != parent.circuit:
            opts["restart"] = parent.child(uid, flips, reset=True)
    return opts


def search(obj, c, method, spec):
    if method not in spec["matched"] + spec.get("controls", []):
        raise ValueError(method)
    start = perf_counter()
    cfg = configuration(obj.task, c)
    starts, _ = obj.space(cfg)
    seed, b, n = c["seed"], c["budget"], obj.n
    batch = spec["batches"][str(b)]
    if method == "coarse":
        from experiments.matrix import CFG

        batch = CFG["budgets"][str(b)]
    meter = Meter(obj, b, seed, batch)
    ledger = meter.ledger
    scale = sum(g.bound for g in obj.groups)
    capacity = 1 if method == "single" else spec["capacity"]
    end = int(b * spec["screen_fraction"]) if method != "no_race" else b - b // 10
    if len(starts) * batch + 4 * batch > end:
        raise ValueError("initial pool too expensive")
    rng_parent, rng_restart, rng_edit, rng_choice, rng_arm, rng_theta, rng_race = [
        np.random.default_rng([seed, i]) for i in range(231, 238)
    ]
    optimizer = ParameterOptimizer("spsa")
    policy = (
        None
        if method in ("random", "allocation", "uniform_short", "classic")
        else Bandit(seed, actions=EDIT)
    )
    if method == "locked_structure":
        # Match replay draws and the initial network exactly, disable parameter movement.
        for group in policy.optimizer.param_groups:
            group["lr"] = 0.0
    scheduler = (
        None
        if method in ("random", "structure", "short", "rule", "uniform_short", "classic")
        else Scheduler()
    )
    pool, initial, trace, history = [], [], [], []
    for i, circuit in enumerate(starts):
        t = Trial.create(circuit, -i)
        loss, se = meter.assess(t, "initial")
        initial.append([circuit, loss, se])
        insert(pool, Entry(t, loss, se, batch), capacity)
    trace.append([ledger.spent, pool[0].loss])
    stale = 0
    signal = {}
    while ledger.spent + 4 * batch <= end:
        step = len(history) + 1
        before = ledger.spent
        source = pool[int(rng_parent.integers(min(4, len(pool))))]
        t = source.trial
        d, k = resources(t.circuit, n)
        valid = options(t, cfg, step, rng_edit, rng_restart, method)
        if not valid:
            break
        snr = signal.get(t.uid, 0.0) if method != "no_signal" else 0.0
        context = [
            1.0,
            n / 8,
            source.loss / scale,
            source.se / scale,
            min(stale / 5, 1.0),
            min(snr / 3, 1.0),
            (end - before) / b,
            d / cfg["depth"],
        ]
        features = context + [k / max(c["limit"], 1), len(pool) / spec["capacity"]]
        legal = list(valid)
        pred = None
        if policy:
            action, vector, prob, pred = policy.choose(features, legal)
        elif method == "classic" and "restart" in legal and len(legal) > 1:
            prob = {a: 0.22 if a == "restart" else 0.78 / (len(legal) - 1) for a in legal}
            action = str(rng_choice.choice(legal, p=list(prob.values())))
        else:
            action = str(rng_choice.choice(legal))
            prob = {a: 1 / len(legal) for a in legal}
        child = valid[action]
        arms = [
            a
            for a in ("explore", "train", "refine")
            if before + COST[a] * batch <= end and (a != "train" or child.params)
        ]
        scores = {}
        if scheduler:
            arm, arm_prob, scores = scheduler.choose(context, arms, rng_arm)
        elif method in ("short", "rule", "uniform_short", "classic"):
            arm = "explore"
            if method == "rule":
                if stale >= 2 and "refine" in arms:
                    arm = "refine"
                elif snr > 1.5 and "train" in arms:
                    arm = "train"
            arm_prob = {arm: 1.0}
        else:
            arm = str(rng_arm.choice(arms))
            arm_prob = {a: 1 / len(arms) for a in arms}
        planned = COST[arm] * batch
        assert meter.can(planned)
        fresh = [key for key in child.params if key not in t.params]
        ratios = []
        for j in range(3 if arm == "train" else 1):
            if not child.params:
                break
            ix = len(meter.log)
            local = fresh if j == 0 and fresh else None
            optimizer.step(child, meter, rng_theta, local, "local" if local else "train")
            a, z = [e for e in meter.log[ix:] if "loss" in e]
            ratios.append(abs(a["loss"] - z["loss"]) / (math.hypot(a["se"], z["se"]) + 1e-8))
        if ratios:
            signal[step] = sum(ratios) / len(ratios)
        each = (planned - (ledger.spent - before)) // 2
        pl, ps = meter.assess(t, "parent", each)
        cl, cs = meter.assess(child, "screen", each)
        assert ledger.spent - before == planned
        previous = pool[0].loss
        source.merge(pl, ps, each)
        insert(pool, Entry(child, cl, cs, each), capacity)
        reward = (pl - cl - 0.25 * math.hypot(ps, cs)) / scale * 4 * batch / planned
        if scheduler and method != "locked_budget":
            scheduler.feedback(arm, context, reward)
        if policy:
            policy.update(vector, reward)
        history.append(
            dict(
                step=step,
                parent=t.uid,
                action=action,
                arm=arm,
                prob=prob,
                arm_prob=arm_prob,
                scores=scores,
                prediction=pred,
                features=features,
                reward=reward,
                retained=any(e.trial.uid == step for e in pool),
                pool=[e.trial.uid for e in pool],
                before=before,
                cost=planned,
                parent_loss=pl,
                child_loss=cl,
                snr=signal.get(step),
                circuit=child.circuit,
            )
        )
        stale = 0 if pool[0].loss < previous else stale + 1
        trace.append([ledger.spent, pool[0].loss])
    # Independent of both search path length and the sealed final stream.
    meter.rng = rng_race
    finalists = pool[: spec["finalists"]] if method != "no_race" else pool[:1]
    race = []
    for i, item in enumerate(finalists):
        shots = ledger.remaining_search // (len(finalists) - i)
        if shots < 2 * len(obj.groups):
            break
        loss, se = meter.assess(item.trial, "race", shots)
        race.append([item.trial.uid, shots, loss, se])
    if race:
        winner = min(range(len(race)), key=lambda j: race[j][2])
        champion = finalists[winner].trial
        trace.append([ledger.spent, race[winner][2]])
    else:
        champion = pool[0].trial
    final, se = meter.assess(champion, "final")
    d, k = resources(champion.circuit, n)
    return dict(
        loss=final,
        se=se,
        initial=initial,
        trace=trace,
        history=history,
        race=race,
        candidate=asdict(champion),
        log=meter.log,
        depth=d,
        two=k,
        spent=ledger.spent,
        final=ledger.spent_final,
        batch=batch,
        seconds=perf_counter() - start,
        learning_seconds=(policy.seconds if policy else 0.0)
        + (scheduler.seconds if scheduler else 0.0),
    )


def main():
    import argparse
    import json
    from pathlib import Path
    from experiments.objectives import SampledObjective

    protocol = json.loads(Path("configs/formal_v3.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--method",
        default="both",
        choices=[x for x in protocol["matched"] + protocol["controls"] if x != "coarse"],
    )
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    task = json.loads(args.task.read_bytes())
    cfg = json.loads(args.resources.read_bytes())
    obj = SampledObjective(task)
    b = cfg["budget"]
    batch = (
        args.batch
        if args.batch is not None
        else protocol["batches"].get(str(b), max(2 * len(obj.groups), b // 80))
    )
    protocol["batches"][str(b)] = batch
    if args.out.exists():
        raise FileExistsError(args.out)
    r = search(obj, cfg, args.method, protocol)
    r.update(task=task, resources=cfg, method=args.method, value=-r["loss"] * obj.sign)
    args.out.mkdir(parents=True)
    (args.out / "design.json").write_text(json.dumps(r, allow_nan=False), encoding="utf8")
    print({key: r[key] for key in ("value", "depth", "two", "spent", "final")})


if __name__ == "__main__":
    main()
