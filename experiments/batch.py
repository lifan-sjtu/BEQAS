from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired BEQAS baselines/ablations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--methods", nargs="+", default=["B0", "B1", "B2", "M1", "M2", "A1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    failures: list[dict[str, object]] = []
    for method in args.methods:
        for seed in args.seeds:
            command = [
                sys.executable,
                "-m",
                "experiments.run",
                "--config",
                args.config,
                "--method",
                method,
                "--seed",
                str(seed),
            ]
            completed = subprocess.run(command, check=False)
            if completed.returncode:
                failures.append({"method": method, "seed": seed, "returncode": completed.returncode})
    if failures:
        Path("results").mkdir(exist_ok=True)
        (Path("results") / "batch_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()

