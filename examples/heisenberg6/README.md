# Heisenberg 6-qubit chain benchmark

Open antiferromagnetic Heisenberg chain:

`H = sum_{i=0..4} (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1})`

- 6 qubits, 15 Pauli terms, 3 QWC measurement groups.
- Exact ground energy under the Pauli convention: **-9.974308535551685**.
- The ground state is highly entangled; a product state cannot approach it. This is deliberately harder than the 6-qubit diagonal MaxCut sample (which can be solved by a depth-1 product circuit).
- The bundled `resources.json` uses 300,000 shots, 6 SPSA steps, depth 32, 32 two-qubit gate limit, seed 42, and the line topology.

The included result is only a baseline from the current M2-SPSA solver (energy **-5.966**, depth 6, 4 CNOTs). The large gap to -9.974 is intentional: use this instance to evaluate improved search, entanglement construction, and budget allocation rather than treating the bundled result as solved.

Run from the repository root:

```bash
python -m experiments.solve_task configs/heisenberg6.task.json configs/heisenberg6.resources.json results/heisenberg6-run
```

In the workbench it appears as the sample **Hamiltonian · 6 比特** under `heisenberg6`.
