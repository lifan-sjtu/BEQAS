"""Run after experiments.initial_pool and experiments.formal_report aggregate."""
from pathlib import Path
import json
import lzma
import shutil
import pandas as pd
from experiments.matrix import check, ROOT
from experiments.formal_report import OUT, RAW


if __name__ == "__main__":
    data = []
    for n in (4, 6, 8):
        src = ROOT / f"pool-{n}.xz"
        dest = RAW / src.name
        if src.exists():
            shutil.copyfile(src, dest)
        with lzma.open(dest, "rt") as f:
            for line in f:
                r = json.loads(line)
                check(r, 30720)
                data.append(
                    {
                        k: r[k]
                        for k in ["n", "task", "seed", "method", "winner", "loss", "depth", "two"]
                    }
                )
    original = pd.read_csv(OUT / "runs.csv")
    keys = ["n", "task", "seed", "method"]
    old = original.query("budget==30720 and noise==0")[keys + ["reference", "scale", "normalized"]]
    a = pd.DataFrame(data).merge(old, on=keys, validate="1:1")
    assert len(a) == 360
    a["pooled"] = (a.loss - a.reference) / a.scale
    a["difference"] = a.pooled - a.normalized
    a.to_csv(OUT / "pool.csv", index=False)
    print(a.groupby(["method", "task"])[["normalized", "pooled", "difference"]].mean())
    print(a.groupby("method")[["normalized", "pooled"]].mean())
