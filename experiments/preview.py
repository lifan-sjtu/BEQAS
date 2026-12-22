"""Ideal diagnostics for an editable circuit. Never writes a search result."""
from math import isfinite
from types import SimpleNamespace

import numpy as np

from experiments.synthesis import TWO, resources, simulate
from experiments.tasks import configuration
from beqas.analysis.exact import hamiltonian_matrix


def evaluate(obj, body):
    cfg = configuration(body["task"], body["resources"])
    obj.space(cfg)
    gates = body["gates"]
    if not isinstance(gates, list) or len(gates) > obj.n * cfg["depth"]:
        raise ValueError("门数超出范围")
    for name, a, b in gates:
        if name not in cfg["gates"] or type(a) is not int or not 0 <= a < obj.n:
            raise ValueError("门或比特不可用")
        if name in TWO:
            if type(b) is not int or [a, b] not in cfg["edges"]:
                raise ValueError("硬件不支持该有向连接")
        elif name.startswith("r"):
            if type(b) not in (int, float) or not isfinite(b) or abs(b) > 1e6:
                raise ValueError("旋转角无效")
        elif b is not None:
            raise ValueError("该门没有参数")
    depth, two = resources(gates, obj.n)
    if depth > cfg["depth"] or two > cfg["limit"]:
        raise ValueError("超出深度或双比特门限制")
    if obj.kind == "diagonal_ising":
        v = simulate(obj.n, obj.initial, gates)
        weights = {format(i, f"0{obj.n}b"): float(abs(x)**2) for i, x in enumerate(v)}
        value = obj.diagnostics(SimpleNamespace(counts={"g0": weights}))["probability"]
    elif obj.kind == "hamiltonian":
        v = simulate(obj.n, obj.initial, gates)
        value = float(np.vdot(v, hamiltonian_matrix(obj.hamiltonian) @ v).real) + obj.raw_offset
    else:
        value = obj.diagnostics(SimpleNamespace(circuit=gates))["ideal"]
    return dict(value=value, depth=depth, two=two, size=len(gates))
