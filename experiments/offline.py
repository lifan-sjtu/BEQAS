from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from beqas.analysis.exact import exact_circuit_energy, exact_ground_energy
from beqas.circuits import Candidate, Genome
from beqas.quantum.hamiltonian import ising_hamiltonian


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline exact diagnostics for a frozen result")
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    with (args.result / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    with (args.result / "best_circuit.json").open(encoding="utf-8") as handle:
        candidate = Candidate.from_dict(json.load(handle))
    with (args.result / "metrics.json").open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    hamiltonian = ising_hamiltonian(int(config["task"]["n_qubits"]), float(config["task"].get("field", 1.0)))
    circuit_energy = exact_circuit_energy(candidate.genome, hamiltonian)
    ground_energy = exact_ground_energy(hamiltonian)
    metrics.update(
        {
            "offline_status": "complete",
            "exact_circuit_energy": circuit_energy,
            "exact_ground_energy": ground_energy,
            "energy_error": circuit_energy - ground_energy,
        }
    )
    with (args.result / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    event_path = args.result / "events.jsonl"
    if event_path.exists():
        selection_events = []
        for line in event_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("type") == "selection_decision" and event.get("incumbent_genome"):
                selection_events.append(event)
        if selection_events:
            shots = [int(event["spent"]) for event in selection_events]
            errors = [
                exact_circuit_energy(Genome.from_dict(event["incumbent_genome"]), hamiltonian) - ground_energy
                for event in selection_events
            ]
            fig, axis = plt.subplots(figsize=(7, 4))
            axis.step(shots, errors, where="post")
            axis.set_xlabel("Cumulative actual shots")
            axis.set_ylabel("Offline incumbent energy error")
            axis.set_title("BEQAS offline diagnostic convergence")
            axis.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(args.result / "convergence_exact_offline.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    main()

