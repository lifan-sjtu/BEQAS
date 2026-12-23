"""Gate metadata, native lowering and resource accounting for phase-1 search.

The search may use expressive two-qubit rotation modules (``rxx``, ``ryy``,
``rzz``) even when the hardware gate set only contains single-qubit rotations
and CNOT.  ``lower_gates`` makes that decomposition explicit; every search-side
resource check and every final QASM export uses the lowered form.  This module
is deliberately independent of any external compiler.
"""
from __future__ import annotations

import math

TWO_ROTATIONS = frozenset({"rxx", "ryy", "rzz"})
NATIVE_TWO_QUBIT = frozenset({"cx", "cz", "swap"})
TWO_QUBIT = NATIVE_TWO_QUBIT | TWO_ROTATIONS
SINGLE_ROTATIONS = frozenset({"rx", "ry", "rz"})
SINGLE_GATES = frozenset({"h", "x", "y", "z", "s", "t", "rx", "ry", "rz"})


def gate_wires(gate):
    name = gate[0]
    if name in TWO_QUBIT:
        return (int(gate[1]), int(gate[2]))
    return (int(gate[1]),)


def gate_angle(gate):
    name = gate[0]
    if name in TWO_ROTATIONS:
        return None if len(gate) < 4 else float(gate[3])
    if name in SINGLE_ROTATIONS:
        return None if len(gate) < 3 else float(gate[2])
    return None


def is_parametric(gate):
    return gate[0] in TWO_ROTATIONS or gate[0] in SINGLE_ROTATIONS


def make_gate(name, first, second=None, angle=None):
    """Build a canonical gate tuple for the supported gate names."""
    if name in TWO_ROTATIONS:
        if second is None or angle is None:
            raise ValueError(f"{name} needs two qubits and an angle")
        return (name, int(first), int(second), float(angle))
    if name in SINGLE_ROTATIONS:
        if angle is None:
            raise ValueError(f"{name} needs an angle")
        return (name, int(first), float(angle))
    if name in NATIVE_TWO_QUBIT:
        if second is None:
            raise ValueError(f"{name} needs two qubits")
        return (name, int(first), int(second))
    return (name, int(first), None)


def _lower_module(gate, keep_identity=False):
    """Expand one high-level module into primitive gates.

    By default a zero-angle RXX/RYY/RZZ is the identity and lowers to no
    gates.  ``keep_identity=True`` reserves the module's eventual hardware
    cost for resource checks, so training an inserted zero-angle gate cannot
    silently violate the depth/two-qubit limits later.
    """
    name = gate[0]
    if (
        keep_identity
        and name in TWO_ROTATIONS
        and abs(float(gate[3])) <= 1e-12
    ):
        gate = (*gate[:3], 1.0)
    if name == "rzz":
        a, b, theta = int(gate[1]), int(gate[2]), float(gate[3])
        if abs(theta) <= 1e-12:
            return []
        return [("cx", a, b), ("rz", b, theta), ("cx", a, b)]
    if name == "rxx":
        a, b, theta = int(gate[1]), int(gate[2]), float(gate[3])
        if abs(theta) <= 1e-12:
            return []
        return [
            ("h", a, None),
            ("h", b, None),
            *[("cx", a, b), ("rz", b, theta), ("cx", a, b)],
            ("h", a, None),
            ("h", b, None),
        ]
    if name == "ryy":
        a, b, theta = int(gate[1]), int(gate[2]), float(gate[3])
        if abs(theta) <= 1e-12:
            return []
        return [
            ("rz", a, -math.pi / 2),
            ("rz", b, -math.pi / 2),
            ("h", a, None),
            ("h", b, None),
            ("cx", a, b),
            ("rz", b, theta),
            ("cx", a, b),
            ("h", a, None),
            ("h", b, None),
            ("rz", a, math.pi / 2),
            ("rz", b, math.pi / 2),
        ]
    if name == "swap":
        a, b = int(gate[1]), int(gate[2])
        if a == b:
            raise ValueError("SWAP requires two distinct qubits")
        return [("cx", a, b), ("cx", b, a), ("cx", a, b)]
    return [gate]


def lower_gate(gate, native=None, keep_identity=False):
    """Lower a gate unless it is itself a native gate of the target hardware."""
    if native and gate[0] in native:
        return [gate]
    return _lower_module(gate, keep_identity=keep_identity)


def lower_gates(gates, native=None, keep_identity=False):
    out = []
    for gate in gates:
        out.extend(lower_gate(gate, native=native, keep_identity=keep_identity))
    return out


def count_resources(gates, n_qubits, native=None, keep_identity=False):
    """Return ``(depth, two_qubit_gate_count)`` after native lowering."""
    lowered = lower_gates(gates, native=native, keep_identity=keep_identity)
    layers = [0] * n_qubits
    two = 0
    for gate in lowered:
        wires = gate_wires(gate)
        if gate[0] in TWO_QUBIT:
            two += 1
        layer = 1 + max(layers[q] for q in wires)
        for q in wires:
            layers[q] = layer
    return max(layers, default=0), two


def module_pool(cfg):
    """Available single rotations and entangling modules for a resource config.

    Expressive modules are exposed when they can be decomposed into the native
    gate set.  Thus the same algorithm can use RXX/RYY/RZZ on an H/RX/RY/RZ/CX
    device without claiming that those modules are free hardware gates.
    """
    allowed = {str(name) for name in cfg["gates"]}
    rotations = [name for name in ("rx", "ry", "rz") if name in allowed]
    entanglers = [name for name in ("cx", "cz", "swap") if name in allowed]
    if "rzz" in allowed or {"cx", "rz"} <= allowed:
        entanglers.append("rzz")
    if "rxx" in allowed or {"h", "cx", "rz"} <= allowed:
        entanglers.append("rxx")
    if "ryy" in allowed or {"h", "cx", "rz"} <= allowed:
        entanglers.append("ryy")
    # Preserve a deterministic order while removing possible duplicates.
    rotations = list(dict.fromkeys(rotations))
    entanglers = list(dict.fromkeys(entanglers))
    return {"rotations": rotations, "entanglers": entanglers}


def legal_circuit(gates, cfg):
    """Check native decomposition legality, coupling-map support and limits."""
    n = int(cfg["n"])
    allowed = set(cfg["gates"])
    edges = {(int(a), int(b)) for a, b in cfg["edges"]}
    lowered = lower_gates(gates, native=allowed, keep_identity=True)
    for gate in lowered:
        name = gate[0]
        if name not in allowed:
            return False
        wires = gate_wires(gate)
        if any(not 0 <= q < n for q in wires) or any(q != int(q) for q in wires):
            return False
        if name in (TWO_QUBIT - TWO_ROTATIONS) and len(set(wires)) != 2:
            return False
        if name in TWO_QUBIT and (int(wires[0]), int(wires[1])) not in edges:
            return False
    depth, two = count_resources(gates, n, native=allowed, keep_identity=True)
    return depth <= int(cfg["depth"]) and two <= int(cfg["limit"])


def as_qasm(gates, n_qubits, initial_label="0" * 1):
    """OpenQASM 2.0 export for the primitive gates used by phase-1 search."""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n_qubits}];"]
    for gate in lower_gates(gates):
        name = gate[0]
        if name in ("cx", "cz"):
            lines.append(f"{name} q[{gate[1]}],q[{gate[2]}];")
        elif name in TWO_ROTATIONS:
            theta = float(gate[3])
            lines.append(f"{name}({theta:.17g}) q[{gate[1]}],q[{gate[2]}];")
        elif name in SINGLE_ROTATIONS:
            lines.append(f"{name}({float(gate[2]):.17g}) q[{gate[1]}];")
        elif name in ("h", "x", "y", "z", "s", "t"):
            lines.append(f"{name} q[{gate[1]}];")
        else:
            raise ValueError(f"cannot export gate {name}")
    return "\n".join(lines) + "\n"
