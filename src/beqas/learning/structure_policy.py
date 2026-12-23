"""Torch contextual structure policy for phase-1 candidate actions.

The policy scores each dynamically generated, legal candidate action.  It is
trained with masked REINFORCE using an EWMA reward baseline.  The state/action
encoders are fixed-width summaries, so the same policy can run on tasks with
different qubit counts and circuit lengths.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .encoders import ACTION_DIM, STATE_DIM


class StructurePolicy:
    def __init__(
        self,
        *,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden: int = 48,
        learning_rate: float = 0.01,
        seed: int = 0,
        entropy_bonus: float = 0.0,
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        self.entropy_bonus = float(entropy_bonus)
        self.seed = int(seed)
        self.rng = np.random.default_rng([int(seed), 991])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.state_net = nn.Sequential(
                nn.Linear(self.state_dim, self.hidden),
                nn.Tanh(),
            )
            self.action_net = nn.Sequential(
                nn.Linear(self.action_dim, self.hidden),
                nn.Tanh(),
            )
            self.head = nn.Linear(self.hidden, 1)
            self.baseline = 0.0
            self.updates = 0
        self.optimizer = torch.optim.Adam(
            list(self.state_net.parameters())
            + list(self.action_net.parameters())
            + list(self.head.parameters()),
            lr=float(learning_rate),
        )
        self._pending = None
        self.last_probabilities = None

    def _tensors(self, state, actions, mask=None):
        sd = torch.as_tensor(np.asarray(state, dtype=np.float32), dtype=torch.float32)
        ad = torch.as_tensor(np.asarray(actions, dtype=np.float32), dtype=torch.float32)
        if sd.ndim != 1 or sd.numel() != self.state_dim:
            raise ValueError("state feature dimension mismatch")
        if ad.ndim != 2 or ad.shape[1] != self.action_dim:
            raise ValueError("action feature dimension mismatch")
        if mask is not None:
            m = torch.as_tensor(np.asarray(mask, dtype=bool), dtype=torch.bool)
            if m.numel() != ad.shape[0]:
                raise ValueError("mask length mismatch")
        else:
            m = torch.ones(ad.shape[0], dtype=torch.bool)
        if not bool(m.any()):
            raise ValueError("empty legal-action mask")
        return sd, ad, m

    def scores(self, state, actions, mask=None):
        sd, ad, m = self._tensors(state, actions, mask)
        s = self.state_net(sd).unsqueeze(0)
        a = self.action_net(ad)
        out = self.head(torch.tanh(s + a)).flatten()
        return out.masked_fill(~m, -1e9)

    def probabilities(self, state, actions, mask=None):
        logits = self.scores(state, actions, mask)
        probability = torch.softmax(logits, dim=0)
        self.last_probabilities = probability.detach().cpu().numpy()
        return probability

    def choose(self, state, actions, mask=None, *, explore: bool = True, rng=None):
        """Pick one legal candidate and retain its differentiable log-prob."""
        probability = self.probabilities(state, actions, mask)
        with torch.no_grad():
            p = probability.detach().cpu().numpy().astype(float)
        if explore:
            generator = self.rng if rng is None else rng
            p = np.maximum(p, 0.0)
            p = p / p.sum()
            index = int(generator.choice(len(p), p=p))
        else:
            index = int(np.argmax(p))
        log_prob = torch.log(probability[index] + 1e-12)
        entropy = -(probability * torch.log(probability + 1e-12)).sum()
        self._pending = (log_prob, entropy)
        return index, p

    def update(self, reward: float, *, entropy_bonus: float | None = None, clip: float = 1.0) -> dict:
        """Apply one REINFORCE update; returns diagnostics for policy history."""
        if self._pending is None:
            raise ValueError("no pending policy decision")
        log_prob, entropy = self._pending
        self._pending = None
        reward = float(reward)
        advantage = reward - self.baseline
        bonus = self.entropy_bonus if entropy_bonus is None else float(entropy_bonus)
        loss = -(log_prob * advantage) - bonus * entropy
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(self.state_net.parameters())
            + list(self.action_net.parameters())
            + list(self.head.parameters()),
            float(clip),
        )
        self.optimizer.step()
        self.updates += 1
        self.baseline = 0.9 * self.baseline + 0.1 * reward
        return {
            "reward": reward,
            "advantage": advantage,
            "loss": float(loss.detach()),
            "entropy": float(entropy.detach()),
            "grad_norm": float(grad_norm.detach()) if hasattr(grad_norm, "detach") else float(grad_norm),
            "baseline": float(self.baseline),
            "updates": int(self.updates),
        }

    def discard(self) -> None:
        self._pending = None

    def snapshot(self) -> dict:
        return {
            "updates": int(self.updates),
            "baseline": float(self.baseline),
            "parameters": sum(p.numel() for p in self.parameters()),
            "rng_state": self.rng.bit_generator.state,
        }

    def parameters(self):
        return list(self.state_net.parameters()) + list(self.action_net.parameters()) + list(
            self.head.parameters()
        )

    def save(self, path) -> None:
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden": self.hidden,
                "seed": self.seed,
                "entropy_bonus": self.entropy_bonus,
                "state_net": self.state_net.state_dict(),
                "action_net": self.action_net.state_dict(),
                "head": self.head.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "baseline": self.baseline,
                "updates": self.updates,
                "rng_state": self.rng.bit_generator.state,
            },
            path,
        )

    @classmethod
    def load(cls, path, *, learning_rate: float = 0.01):
        data = torch.load(path, map_location="cpu", weights_only=False)
        policy = cls(
            state_dim=int(data["state_dim"]),
            action_dim=int(data["action_dim"]),
            hidden=int(data.get("hidden", 48)),
            learning_rate=learning_rate,
            seed=int(data.get("seed", 0)),
            entropy_bonus=float(data.get("entropy_bonus", 0.0)),
        )
        policy.state_net.load_state_dict(data["state_net"])
        policy.action_net.load_state_dict(data["action_net"])
        policy.head.load_state_dict(data["head"])
        policy.optimizer.load_state_dict(data["optimizer"])
        policy.baseline = float(data.get("baseline", 0.0))
        policy.updates = int(data.get("updates", 0))
        if data.get("rng_state") is not None:
            policy.rng.bit_generator.state = data["rng_state"]
        return policy
