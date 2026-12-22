"""Replay the frozen search with an independent counter around sample()."""
import json
from pathlib import Path
from experiments.objectives import SampledObjective
from experiments.tasks import configuration
from beqas.search.unified import search

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "research"


def replay(name):
    folder = ROOT / "examples" / name
    task, settings = [
        json.loads((folder / (f + ".json")).read_bytes()) for f in ("task", "resources")
    ]
    cfg = configuration(task, settings)
    obj = SampledObjective(task)
    sample = obj.sample
    calls = []

    def observe(circuit, group, shots, rng):
        counts = sample(circuit, group, shots, rng)
        calls.append([group.group_id, shots, sum(counts.values())])
        return counts

    obj.sample = observe
    candidate, ledger, trace, events = search(obj, cfg, *obj.space(cfg))
    assert calls == [[g, v, v] for event in events for g, v in event["allocation"].items()]
    assert sum(c[2] for c in calls) == ledger.spent <= settings["budget"]
    assert ledger.spent_final == settings["budget"] // 10 and not ledger.pending
    assert all(e["purpose"] != "final" for e in events[:-1]) and events[-1]["purpose"] == "final"
    result = dict(
        config=cfg,
        calls=calls,
        events=events,
        gates=candidate.circuit,
        confirmed=candidate.score * obj.sign,
        spent=ledger.spent,
    )
    frozen = json.loads((folder / "design.json").read_bytes())
    print(
        name,
        len(calls),
        result["spent"],
        result["confirmed"],
        frozen["confirmed"],
        json.loads(json.dumps(candidate.circuit)) == frozen["gates"],
    )
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in ("pauli", "bell"):
        data = replay(name)
        assert replay(name) == data
        (OUT / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
