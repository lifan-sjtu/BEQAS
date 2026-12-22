import torch
from beqas.learning import Bandit


def test_feedback_changes_policy(tmp_path):
    p = Bandit(42)
    args = ([0.0] * 10, ["drop", "train"])
    action, x, old, _ = p.choose(*args, epsilon=0.0)
    before = [t.detach().clone() for t in p.net.parameters()]
    for _ in range(24):
        p.update(x, -2.0)
    new = p.choose(*args, epsilon=0.0)[2]
    assert old != new and "rewire" not in new
    assert any(not torch.equal(x, y) for x, y in zip(before, p.net.parameters()))
    p.save(tmp_path / "model.pt")
    assert len(torch.load(tmp_path / "model.pt", weights_only=True)["replay"]) == 24
