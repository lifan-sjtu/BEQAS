import pytest
import numpy as np
from experiments.noisy import compile_native, Channels


def test_swap_direction():
    c = dict(gates=["cx"], edges=[[0, 1]], n=2, depth=3, limit=3)
    with pytest.raises(ValueError):
        compile_native([("swap", 0, 1)], c)
    c["edges"].append([1, 0])
    assert compile_native([("swap", 0, 1)], c)[1:] == (3, 3)


@pytest.mark.parametrize("p", [0, 0.01, 0.05])
def test_noise(p):
    task = dict(version=2, n_qubits=2, objective=dict(type="state", target="ghz"))
    obj = Channels(task, p)
    obj.space(dict(initial="00", n=2, gates=["h", "cx"], edges=[[0, 1]], limit=1, depth=2))
    counts = obj.sample(
        [("h", 0, None), ("cx", 0, 1)], obj.groups[0], 20000, np.random.default_rng(42)
    )
    assert sum(counts.values()) == 20000
    assert (counts["hit"] == 20000) == (p == 0)
