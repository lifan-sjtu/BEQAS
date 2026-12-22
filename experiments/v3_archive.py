"""Audit log costs before archiving complete cells. No access from the search runner."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import lzma
import time
from itertools import product

CFG = json.loads(Path("configs/formal_v2.json").read_bytes())
SPEC = json.loads(Path("configs/formal_v3.json").read_bytes())
OUT = Path("docs/formal_v3")
RAW = OUT / "raw"
ROOT = Path("results/v3")
SUITES = ("reference", "matched", "controls")
METHODS = sum((SPEC[s] for s in SUITES), [])


def verify(r):
    b = r["budget"]
    total = final = 0
    for e in r["log"]:
        assert e["shots"] > 0
        if e["purpose"] == "final":
            final += e["shots"]
        else:
            assert not final
        total += e["shots"]
        assert e["remaining"] == b - total >= 0
    assert total == b == r["spent"] and final == r["final"] == b // 10
    assert r["two"] <= CFG["limit"] and r["depth"] <= CFG["depth"]
    if "initial" in r:
        assert (
            sum(h["cost"] for h in r["history"])
            + len(r["initial"]) * r["batch"]
            + sum(stage[1] for stage in r["race"])
            + final
            == b
        )
        for h in r["history"]:
            assert h["action"] in h["prob"] and h["arm"] in h["arm_prob"]
            assert abs(sum(h["prob"].values()) - 1) < 1e-7
            assert abs(sum(h["arm_prob"].values()) - 1) < 1e-7


def paths(suite, n, task):
    for b, m, seed in product(map(int, SPEC["batches"]), SPEC[suite], CFG["seeds"]):
        yield ROOT / f"{task}-{n}-{b}" / f"{m}-{seed}.json.gz", (n, task, b, m, seed)


def archive(wait=False):
    RAW.mkdir(parents=True, exist_ok=True)
    pending = list(product(SUITES, CFG["sizes"], CFG["tasks"]))
    while pending:
        progress = False
        for suite, n, task in pending.copy():
            entries = list(paths(suite, n, task))
            if not all(f.exists() for f, _ in entries):
                continue
            dest = RAW / f"{suite}-{n}-{task}.jsonl.xz"
            with lzma.open(dest.with_suffix(".tmp"), "wb", preset=1) as out:
                for path, key in entries:
                    with gzip.open(path, "rb") as f:
                        raw = f.read()
                    r = json.loads(raw)
                    assert tuple(r[k] for k in ("n", "task", "budget", "method", "seed")) == key
                    verify(r)
                    out.write(raw + b"\n")
            dest.with_suffix(".tmp").replace(dest)
            pending.remove((suite, n, task))
            print(len(pending), dest, flush=True)
            progress = True
        if not progress:
            if not wait:
                raise RuntimeError(f"Incomplete: {pending}")
            time.sleep(10)
    (OUT / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  raw/{f.name}\n"
            for f in sorted(RAW.glob("*.xz"))
        ),
        encoding="ascii",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    archive(parser.parse_args().wait)
