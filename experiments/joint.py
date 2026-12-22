"""Opt-in joint architecture and parameter search on sampled tasks."""
from dataclasses import asdict
import math
from time import perf_counter

from beqas.learning import Bandit
from beqas.optimization import Trial, ParameterOptimizer
from beqas.trainability import probe
from beqas.search.meter import Meter
from experiments.synthesis import resources, TWO
from experiments.objectives import SampledObjective
from experiments.tasks import configuration


def proposals(t, cfg, uid, rng, reset=False):
    """Mask by constructing only feasible edits. A reference preserves its ID."""
    refs = list(range(len(t.circuit)))
    n = cfg["n"]
    limit = cfg["limit"]
    allowed = cfg["gates"]
    pool = [
        (name, q, 0.0 if name.startswith("r") else None)
        for name in allowed
        if name not in TWO
        for q in range(n)
    ]
    pool.extend((name, a, b) for name in allowed if name in TWO for a, b in cfg["edges"])
    out = {}

    def offer(action, edits):
        if action in out:
            return
        trial = t.child(uid, edits, reset)
        d, k = resources(trial.circuit, n)
        if d <= cfg["depth"] and k <= limit and trial.circuit != t.circuit:
            out[action] = trial

    rng.shuffle(pool)
    for g in pool:
        offer("add", refs + [g])
        if "add" in out:
            break
    for i in map(int, rng.permutation(len(refs))):
        offer("drop", refs[:i] + refs[i + 1 :])
        for g in pool:
            same = g[0] == t.circuit[i][0]
            if same and g[0] not in TWO:
                continue
            offer("rewire" if same else "replace", refs[:i] + [g] + refs[i + 1 :])
            if "replace" in out and ("rewire" in out or t.circuit[i][0] not in TWO):
                break
    if t.params:
        out["train"] = t.child(uid, refs)
    return out


def run(
    task,
    settings,
    method="full",
    optimizer="spsa",
    batch=200,
    checkpoint=None,
    objective=None,
    initial=None,
    verification=None,
    probe_control="normal",
):
    if probe_control not in ("normal", "cost", "shadow", "feature"):
        raise ValueError(probe_control)
    start = perf_counter()
    cfg = configuration(task, settings)
    obj = objective if objective is not None else SampledObjective(task)
    starts, _ = obj.space(cfg)
    n = obj.n
    if optimizer == "adam" and obj.kind == "distribution":
        raise ValueError("Parameter shift cannot directly differentiate TV")
    if verification is not None:
        verification.space(cfg)
    meter = Meter(obj, cfg["budget"], cfg["seed"], batch, verification)
    ledger = meter.ledger
    opt = ParameterOptimizer(optimizer)
    rng = meter.actions
    learned = method in ("full", "no_probe", "static", "reset_state", "no_extra", "policy")
    model = Bandit(cfg["seed"]) if learned else None
    diagnose = method in ("full", "static", "reset_state", "no_extra", "no_policy")
    dynamic = method not in ("static", "random", "evolution", "fixed")
    if not learned and method not in (
        "fixed",
        "evolution",
        "random",
        "no_policy",
        "adapt",
        "dynamic",
    ):
        raise ValueError(method)
    scale = max(1.0, sum(g.bound for g in obj.groups))
    if not meter.can(batch):
        raise ValueError("batch exceeds search budget")
    if initial is None:
        initial = next((a for a in starts if a and a[0][0].startswith("r")), starts[-1])
    initial = tuple(map(tuple, initial))
    d, k = resources(initial, n)
    if d > cfg["depth"] or k > cfg["limit"]:
        raise ValueError("invalid seed resources")
    for name, a, b in initial:
        if (
            name not in cfg["gates"]
            or not 0 <= a < n
            or (name in TWO and [a, b] not in cfg["edges"])
        ):
            raise ValueError("invalid seed gate")
    leader = Trial.create(initial)
    loss, se = meter.assess(leader, "initial")
    history = []
    trace = [[ledger.spent, loss]]
    stale = 0
    spent_probe = 0
    snr = 0.0
    uid = 0
    # Reserve an independent pre-freeze assessment. The final bucket stays inaccessible.
    while meter.can(5 * batch):
        uid += 1
        before = ledger.spent
        parent = leader
        parent_loss = loss
        d, k = resources(parent.circuit, n)
        choices = proposals(parent, cfg, uid, rng, method == "reset_state")
        if method == "fixed":
            choices = {a: t for a, t in choices.items() if a == "train"}
        info = None
        solved = obj.kind == "state" and loss <= -1 and stale >= 2
        if (
            diagnose
            and uid % 2 == 1
            and spent_probe + 6 * batch <= 0.2 * cfg["budget"]
            and meter.can(11 * batch)
        ):
            if probe_control == "cost":
                # Shadow calls still occupy the ledger, but do not advance search streams.
                import numpy as np

                saved = meter.rng, meter.actions
                meter.rng = np.random.default_rng([cfg["seed"], uid, 81])
                meter.actions = np.random.default_rng([cfg["seed"], uid, 82])
            info = probe(parent, meter, stale, solved)
            if probe_control == "cost":
                meter.rng, meter.actions = saved
            if info:
                spent_probe += info["cost"]
                if probe_control in ("normal", "feature"):
                    snr = info["snr"]
        if stale >= 3 and method != "fixed":
            choices["stop"] = None
        if not choices:
            break
        state = [
            d / cfg["depth"],
            len(parent.circuit) / (n * cfg["depth"]),
            k / max(1, cfg["limit"]),
            len(cfg["edges"]) / (n * (n - 1)),
            len(obj.groups) / n,
            loss / scale,
            se / scale,
            min(snr, 10) / 10,
            min(1, stale / 5),
            ledger.remaining_search / cfg["budget"],
        ]
        forced = None
        if info and info["reason"] == "converged":
            forced = "stop"
        elif info and info["reason"] == "stalled":
            forced = next((a for a in ("drop", "replace", "add") if a in choices), None)
        elif info and info["reason"] == "noisy" and "train" in choices:
            forced = "train"
        if probe_control != "normal":
            forced = None
        pred = x = None
        if forced:
            action = forced
            probabilities = {action: 1.0}
        elif learned:
            action, x, probabilities, pred = model.choose(state, list(choices))
        elif method == "adapt":
            # Screen eligible rotation insertions with fully charged shift pairs.
            candidates = []
            for q in range(n):
                for g in cfg["gates"]:
                    if not g.startswith("r") or not meter.can(7 * batch):
                        continue
                    child = parent.child(uid, list(range(len(parent.ids))) + [(g, q, 0.0)])
                    if resources(child.circuit, n)[0] > cfg["depth"]:
                        continue
                    vals = [
                        meter.measure(uid, child.bind({child.ids[-1]: s}), "screen_shift")[0]
                        for s in (math.pi / 2, -math.pi / 2)
                    ]
                    candidates.append((abs(vals[0] - vals[1]), child))
            if candidates:
                choices["add"] = max(candidates, key=lambda x: x[0])[1]
                action = "add"
            elif "train" in choices:
                action = "train"
            else:
                break
            probabilities = {action: 1.0}
        elif method == "evolution":
            # Tournament among two sampled edits, all screens are charged.
            keys = list(choices)
            picks = rng.choice(keys, min(2, len(keys)), replace=False)
            ranking = [
                (meter.assess(choices[a], "tournament")[0], str(a)) for a in picks if a != "stop"
            ]
            action = min(ranking)[1] if ranking else "stop"
            probabilities = {a: len(picks) / len(keys) for a in keys}
        else:
            action = str(rng.choice(list(choices)))
            probabilities = {a: 1 / len(choices) for a in choices}
        event = dict(
            uid=uid,
            parent=parent.uid,
            action=action,
            probabilities=probabilities if method != "evolution" else None,
            features=state,
            probe=info,
            forced=bool(forced),
            prediction=pred,
        )
        history.append(event)
        if action == "stop":
            event.update(cost=ledger.spent - before, stop=True)
            if x is not None:
                event.update(reward=0.0, training_loss=model.update(x, 0.0))
            break
        child = choices[action]
        # Equal fresh parent and child budgets for reward and selection.
        new = [key for key in child.params if key not in parent.params]
        active = new or list(child.params)
        cost = opt.evaluations(len(active)) * batch
        if active and meter.can(cost + 3 * batch):
            opt.step(child, meter, rng, active, "local" if new else "trial")
        pl, ps = meter.assess(parent, "parent")
        cl, cs = meter.assess(child)
        delta = pl - cl
        uncertainty = math.hypot(ps, cs)
        extra = opt.evaluations(len(child.params)) * batch
        if (
            dynamic
            and method != "no_extra"
            and child.params
            and meter.can(extra + 3 * batch)
            and delta + 1.96 * uncertainty >= 0
        ):
            opt.step(child, meter, rng, stage="extend")
            cl, cs = meter.assess(child, "extend_check")
            delta = pl - cl
            uncertainty = math.hypot(ps, cs)
        if meter.can(3 * batch) and (not dynamic or abs(delta) <= 1.96 * uncertainty):
            pl, ps = meter.assess(parent, "refine")
            cl, cs = meter.assess(child, "refine")
            delta = pl - cl
        depth, two = resources(child.circuit, n)
        used = ledger.spent - before
        reward = delta / scale / (used / cfg["budget"]) - 0.01 * (depth - d) - 0.02 * (two - k)
        accepted = delta > 0 or (delta == 0 and len(child.circuit) <= len(parent.circuit))
        if method == "fixed":
            accepted = True
        if x is not None:
            event.update(training_loss=model.update(x, reward), prediction_error=pred - reward)
        stale = 0 if accepted and delta > 1.96 * math.hypot(ps, cs) else stale + 1
        if accepted:
            leader, loss, se = child, cl, cs
        else:
            loss, se = pl, ps
        event.update(
            accepted=accepted,
            candidate=asdict(child),
            cost=used,
            reward=reward,
            parent_loss=pl,
            child_loss=cl,
            improvement=delta,
        )
        trace.append([ledger.spent, loss])

    tune_cost = opt.evaluations(len(leader.params)) * batch
    if (
        leader.params
        and meter.can(tune_cost + 2 * batch)
        and not (history and history[-1].get("stop"))
    ):
        tuned = leader.child(uid + 1, list(range(len(leader.ids))))
        opt.step(tuned, meter, rng, stage="tune")
        if meter.assess(tuned, "tune_check")[0] < meter.assess(leader, "tune_check")[0]:
            leader = tuned
    # Allocate unspent search shots to frozen pre-validation, never train on final.
    if ledger.remaining_search >= 2 * len(obj.groups):
        trace.append(
            [
                ledger.spent + ledger.remaining_search,
                meter.assess(leader, "refine", ledger.remaining_search)[0],
            ]
        )
    final, error = meter.assess(leader, "final")
    assert ledger.spent == sum(r["shots"] for r in meter.log)
    if checkpoint and model:
        model.save(checkpoint)
    depth, two = resources(leader.circuit, n)
    return dict(
        method=method,
        seed=cfg["seed"],
        candidate=asdict(leader),
        depth=depth,
        two=two,
        loss=final,
        value=-final * obj.sign,
        se=error,
        spent=ledger.spent,
        final=ledger.spent_final,
        log=meter.log,
        trace=trace,
        history=history,
        seconds=perf_counter() - start,
        learning_seconds=model.seconds if model else 0.0,
        probe_shots=spent_probe,
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", default="full")
    parser.add_argument("--optimizer", choices=["adam", "spsa", "reset"], default="spsa")
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--noise", type=float, default=0.0)
    args = parser.parse_args()
    task = json.loads(args.task.read_bytes())
    settings = json.loads(args.resources.read_bytes())
    backend = None
    if args.noise:
        from experiments.noisy import Channels

        backend = Channels(task, args.noise)
    args.output.mkdir(parents=True, exist_ok=False)
    r = run(
        task, settings, args.method, args.optimizer, args.batch, args.output / "online.pt", backend
    )
    r.update(
        task=task, settings=settings, optimizer=args.optimizer, batch=args.batch, noise=args.noise
    )
    (args.output / "run.json").write_text(json.dumps(r, allow_nan=False), encoding="utf8")
    print(
        {
            k: r[k]
            for k in ("value", "spent", "final", "depth", "two", "probe_shots", "learning_seconds")
        }
    )
