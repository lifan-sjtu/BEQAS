"""Offline, batched real-amplitude reference for a global projector."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs/research"


def projector(angles, shift, grow=False):
    # Each row is an independent initialization. q0 is most significant.
    batch, depth, n = angles.shape
    state = np.zeros((batch, 2**n))
    state[:, 0] = 1
    ix = np.arange(2**n)
    for layer in range(depth):
        for q in range(n):
            theta = angles[:, layer, q] + (shift if layer == q == 0 else 0)
            bit = 1 << (n - 1 - q)
            c, s = np.cos(theta[:, None] / 2), np.sin(theta[:, None] / 2)
            if grow and layer:
                ctrl = 1 << ((n - q) % n)
                swap = ix ^ (((ix & ctrl) > 0) * bit)
                state = state[:, swap]
            state = c * state + s * state[:, ix ^ bit] * np.where(ix & bit, 1, -1)
            if grow and layer:
                state = state[:, swap]
        if not grow or not layer:
            for q in range(n - 1):
                bit = 1 << (n - 2 - q)
                state = state[:, ix ^ (((ix & (2 * bit)) > 0) * bit)]
    return state[:, 0] ** 2


def main():
    rng = np.random.default_rng(42)
    sizes = [4, 6, 8, 10, 12]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    with (OUT / "variance.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["family", "n", "layers", "init", "ideal", "sample", "se", "snr", "shots"])
        for family, depth in (
            ("random", 1),
            ("random", 4),
            ("random", 8),
            ("near", 8),
            ("grow", 4),
        ):
            variances, snrs = [], []
            for n in sizes:
                a = rng.uniform(-np.pi, np.pi, (30, depth, n))
                if family == "near":
                    a = rng.normal(0, 0.05, a.shape)
                if family == "grow":
                    a[:, 1:] = rng.normal(0, 0.02, a[:, 1:].shape)
                p = np.array([projector(a, s, family == "grow") for s in (np.pi / 2, -np.pi / 2)])
                ideal = (p[0] - p[1]) / 2
                counts = rng.binomial(512, p.clip(0, 1))
                sample = (counts[0] - counts[1]) / 1024
                regular = (counts + 0.5) / 513
                se = np.sqrt((regular * (1 - regular)).sum(0) / 512) / 2
                snr = abs(sample) / se
                for i in range(30):
                    w.writerow([family, n, depth, i, ideal[i], sample[i], se[i], snr[i], 1024])
                variances.append(ideal.var(ddof=1))
                snrs.append(np.median(snr))
            label = f"{family} L={depth}"
            axes[0].semilogy(sizes, variances, "o-", label=label)
            axes[1].plot(sizes, snrs, "o-", label=label)
            print(label, variances[0], variances[-1])
    for ax, y in zip(axes, ["Ideal gradient variance", "Median sampled SNR"]):
        ax.set(xlabel="Qubits", ylabel=y)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "variance.png")


if __name__ == "__main__":
    main()
