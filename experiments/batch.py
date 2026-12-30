from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired BEQAS baselines/ablations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--methods", nargs="+", default=["B0", "B1", "B2", "M1", "M2", "A1", "C1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.output_root is not None:
        args.output_root.mkdir(parents=True, exist_ok=True)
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
            if args.output_root is not None:
                command.extend(
                    [
                        "--output",
                        str(args.output_root / f"{method}_seed{seed}"),
                    ]
                )
            completed = subprocess.run(command, check=False)
            if completed.returncode:
                failures.append({"method": method, "seed": seed, "returncode": completed.returncode})
    if failures:
        failure_root = args.output_root or Path("results")
        failure_root.mkdir(parents=True, exist_ok=True)
        (failure_root / "batch_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()

