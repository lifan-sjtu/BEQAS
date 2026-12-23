"""Per-run contextual bandit and architecture policies."""
from collections import deque
from time import perf_counter
import numpy as np
import torch
from torch import nn

ACTIONS = ("add", "drop", "replace", "rewire", "train", "stop")


class Bandit:
    def __init__(self, seed, features=10, actions=ACTIONS):
        self.actions = tuple(actions)
        self.random = np.random.default_rng([seed, 123])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(features + len(self.actions), 24), nn.Tanh(), nn.Linear(24, 1)
            )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.01)
        self.buffer = deque(maxlen=256)
        self.seconds = 0.0

    def choose(self, state, legal, epsilon=0.25):
        if not legal:
            raise ValueError("empty mask")
        x = torch.tensor(
            [list(state) + [float(k == a) for k in self.actions] for a in legal], dtype=torch.float32
        )
        with torch.no_grad():
            scores = self.net(x).flatten()
        prob = np.full(len(legal), float(epsilon) / len(legal))
        prob[int(scores.argmax())] += 1 - epsilon
        i = int(self.random.choice(len(legal), p=prob))
        return legal[i], x[i], dict(zip(legal, map(float, prob))), float(scores[i])

    def update(self, x, reward):
        start = perf_counter()
        self.buffer.append((x, reward))
        subset = self.random.choice(len(self.buffer), min(16, len(self.buffer)), replace=False)
        inputs, targets = zip(*(self.buffer[int(i)] for i in subset))
        loss = nn.functional.smooth_l1_loss(
            self.net(torch.stack(inputs)).flatten(), torch.tensor(targets, dtype=torch.float32)
        )
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.seconds += perf_counter() - start
        return float(loss.detach())

    def save(self, path):
        torch.save(
            dict(
                model=self.net.state_dict(),
                optimizer=self.optimizer.state_dict(),
                replay=list(self.buffer),
            ),
            path,
        )


from .dqas import DQASPolicy, default_op_pool, run_dqas
from .structure_policy import StructurePolicy

__all__ = [
    "Bandit",
    "DQASPolicy",
    "default_op_pool",
    "run_dqas",
    "StructurePolicy",
]
