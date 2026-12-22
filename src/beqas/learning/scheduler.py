"""Contextual ridge bandit: each arm requests a complete charged work package."""
import numpy as np
from time import perf_counter

ARMS = ("explore", "train", "probe", "refine")
COST = dict(explore=4, train=8, probe=6, refine=6)


class Scheduler:
    def __init__(self, prior=None):
        self.precision = np.stack([np.eye(8) for _ in ARMS])
        self.reward = np.zeros((len(ARMS), 8))
        if prior is not None:
            self.precision[:] = prior["precision"]
            self.reward[:] = prior["reward"]
        self.seconds = 0.0

    def export(self):
        return dict(precision=self.precision.tolist(), reward=self.reward.tolist())

    def choose(self, features, legal, rng):
        x = np.asarray(features)
        scores = {}
        for name in legal:
            i = ARMS.index(name)
            v = np.linalg.solve(self.precision[i], x)
            scores[name] = float(v @ self.reward[i] + 0.12 * np.sqrt(v @ x))
        probs = np.full(len(legal), 0.15 / len(legal))
        probs[np.argmax(list(scores.values()))] += 0.85
        return str(rng.choice(legal, p=probs)), dict(zip(legal, map(float, probs))), scores

    def feedback(self, arm, x, reward):
        start = perf_counter()
        i = ARMS.index(arm)
        self.precision[i] += np.outer(x, x)
        self.reward[i] += np.asarray(x) * float(np.clip(reward, -1.0, 1.0))
        self.seconds += perf_counter() - start
