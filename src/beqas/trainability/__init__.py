"""A local statistical warning is not evidence of exponential scaling."""
import math
import numpy as np


def classify(snr, se, stagnant, converged):
    if converged:
        return "converged"
    if stagnant >= 3:
        return "stalled"
    return "noisy" if snr < 1 and se > 0.01 else "resolved"


def probe(t, meter, stagnant, converged=False):
    if not t.params or not meter.can(4 * meter.batch):
        return None
    key = list(t.params)[int(meter.actions.integers(len(t.params)))]
    before = meter.ledger.spent
    gradients, errors = [], []
    for i in range(3):
        if i == 2 and (reason != "noisy" or not meter.can(2 * meter.batch)):
            break
        pair = [
            meter.measure(t.uid, t.bind({key: t.params[key] + s}), "probe")
            for s in (math.pi / 2, -math.pi / 2)
        ]
        gradients.append((pair[0][0] - pair[1][0]) / 2)
        errors.append(math.hypot(pair[0][1], pair[1][1]) / 2)
        mean = float(np.mean(gradients))
        se = math.hypot(*errors) / len(errors)
        if i:
            se = max(se, float(np.std(gradients, ddof=1) / math.sqrt(i + 1)))
        snr = abs(mean) / (se + 1e-9)
        reason = classify(snr, se, stagnant, converged)
    return dict(
        key=key,
        gradient=mean,
        se=se,
        snr=snr,
        reason=reason,
        cost=meter.ledger.spent - before,
        repeats=len(gradients),
    )
