"""Shot-normalized pairwise reward for structure-policy learning."""
from __future__ import annotations

import math


def structure_reward(
    parent_loss: float,
    child_loss: float,
    shots_used: int,
    *,
    parent_se: float = 0.0,
    child_se: float = 0.0,
    parent_depth: int = 0,
    child_depth: int = 0,
    parent_two: int = 0,
    child_two: int = 0,
    reference_shots: float = 1000.0,
    lambda_depth: float = 1e-3,
    lambda_two: float = 1e-2,
    clip: float = 5.0,
) -> dict:
    """Reward a child against a comparably trained parent.

    Both losses minimize an objective, so ``parent_loss - child_loss`` is the
    raw improvement.  The improvement is divided by the amount of new shot
    budget consumed (relative to ``reference_shots``) and damped when the
    improvement is small compared with the combined finite-shot uncertainty.
    Depth and two-qubit gate growth are charged only when they make the child
    more expensive; shrinking a circuit is never penalized.
    """
    if shots_used < 0:
        raise ValueError("shots_used must be non-negative")
    improvement = float(parent_loss) - float(child_loss)
    uncertainty = math.hypot(max(0.0, float(parent_se)), max(0.0, float(child_se)))
    confidence = 1.0
    if uncertainty > 0.0:
        confidence = min(1.0, abs(improvement) / (1.96 * uncertainty))
        # A 95% confidence interval that still crosses zero gets no reward.
        if abs(improvement) < 1.96 * uncertainty:
            confidence *= 0.5
    accuracy_term = improvement / (max(0.0, shots_used) / reference_shots + 1.0)
    depth_penalty = lambda_depth * max(0, int(child_depth) - int(parent_depth))
    two_penalty = lambda_two * max(0, int(child_two) - int(parent_two))
    raw = confidence * accuracy_term - depth_penalty - two_penalty
    reward = max(-clip, min(clip, raw))
    return {
        "reward": float(reward),
        "improvement": improvement,
        "accuracy_term": float(accuracy_term),
        "confidence": float(confidence),
        "depth_penalty": float(depth_penalty),
        "two_penalty": float(two_penalty),
        "shots_used": int(shots_used),
    }
