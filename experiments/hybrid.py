"""Post-search, input-specific MPS pruning and switchable ZZ compilation."""
import math
import numpy as np
from experiments.synthesis import TWO, simulate
from experiments.preview import evaluate

I = np.eye(2, dtype=complex)
X = I[::-1]
Z = np.diag([1., -1.])
SINGLE = dict(h=(X+Z)/np.sqrt(2), x=X, y=1j*X@Z, z=Z,
              s=np.diag([1, 1j]), t=np.diag([1, np.exp(1j*np.pi/4)]))
PAIR = dict(cx=np.eye(4)[[0,1,3,2]], swap=np.eye(4)[[0,2,1,3]],
            cz=np.diag([1,1,1,-1]))


def matrix(g):
    name, _, b = g
    if name.startswith("r"):
        return np.cos(b/2)*I - 1j*np.sin(b/2)*SINGLE[name[1]]
    return PAIR[name] if name in TWO else SINGLE[name]


def split(t):
    u, s, vh = np.linalg.svd(t.reshape(t.shape[0]*2, -1), full_matrices=False)
    rank = max(1, int((s > 1e-13*s[0]).sum()))
    return u[:, :rank].reshape(-1, 2, rank), s[:rank, None]*vh[:rank]


def mps(vector, n):
    out, t = [], vector.reshape(1, -1)
    for _ in range(n-1):
        site, t = split(t)
        out.append(site)
    return out + [t.reshape(-1, 2, 1)]


def apply(sites, gate, inverse=False):
    out = sites.copy()
    name, a, b = gate
    u = matrix(gate)
    if inverse:
        u = u.conj().T
    if name not in TWO:
        out[a] = np.einsum("ij,ajb->aib", u, out[a])
        return out

    def adjacent(i, op):
        t = np.einsum("pqij,aib,bjc->apqc", op.reshape(2,2,2,2),
                      out[i], out[i+1], optimize=True)
        out[i], rest = split(t)
        out[i+1] = rest.reshape(-1, 2, t.shape[-1])

    swap = PAIR["swap"]
    if a > b:
        a, b, u = b, a, swap @ u @ swap
    # Virtual permutations change tensor order only, never the hardware circuit.
    for i in range(b-1, a, -1):
        adjacent(i, swap)
    adjacent(a, u)
    for i in range(a+1, b):
        adjacent(i, swap)
    return out


def fidelity(left, right):
    env = np.ones((1,1), complex)
    for x, y in zip(left, right):
        env = np.einsum("ab,aic,bid->cd", env, x.conj(), y, optimize=True)
    return min(1., float(abs(env.item())**2))


def prune(initial, n, gates, tolerance):
    # Prefix tensors share unchanged sites. Pull the original output back through
    # the retained suffix so every trial is checked against the same reference.
    prefix = [mps(initial, n)]
    for g in gates:
        prefix.append(apply(prefix[-1], g))
    target = prefix[-1]
    kept, i = [], len(gates)
    while i:
        for width in (2, 1):
            if i >= width and fidelity(prefix[i-width], target) >= 1-tolerance-1e-12:
                i -= width
                break
        else:
            i -= 1
            kept.append(gates[i])
            target = apply(target, gates[i], inverse=True)
    return kept[::-1], max(t.shape[-1] for chain in prefix for t in chain)


def schedule(gates, coupling):
    # H/hbar = 2*pi*J ZZ. J in MHz gives time in microseconds.
    ops = []
    def entangle(a, b, cx):
        if cx:
            ops.append(["h", b, None])
        ops.extend([["rz", a, -np.pi/2], ["rz", b, -np.pi/2],
                    ["zz", a, b, 1/(8*coupling)]])
        if cx:
            ops.append(["h", b, None])

    for name, a, b in gates:
        if name == "swap":
            entangle(a, b, True)
            entangle(b, a, True)
            entangle(a, b, True)
        elif name in TWO:
            entangle(a, b, name == "cx")
        else:
            ops.append([name, a, b])
    return ops


def evolve(initial, n, ops, coupling, bias):
    v = initial.reshape([2]*n)
    for op in ops:
        if op[0] == "zz":
            _, a, b, time = op
            dims = [2 if j in (a,b) else 1 for j in range(n)]
            angle = 2*np.pi*coupling*(1+bias)*time
            v = v*np.exp(-1j*angle*np.array([1,-1,-1,1])).reshape(dims)
        else:
            v = np.moveaxis(np.tensordot(matrix(op), v, axes=(1, op[1])), 0, op[1])
    return v.ravel()


def compile_design(obj, body):
    coupling, bias, tol = (float(body.get(k, d)) for k, d in
                           (("mhz", 1), ("bias", 0), ("tolerance", 0)))
    if not (0.001 <= coupling <= 1000 and -0.5 <= bias <= 0.5 and 0 <= tol <= .01):
        raise ValueError("请检查耦合、偏差和容差")
    before = evaluate(obj, body)
    gates = body["gates"]
    initial, n = obj.initial, obj.n
    ref = simulate(n, initial, gates)
    compact, peak = prune(initial, n, gates, tol)
    after = evaluate(obj, dict(body, gates=compact))
    overlap = lambda v: min(1., float(abs(np.vdot(ref, v))**2))
    # Independent DeepQuantum check and objective guard, including energy scale.
    if (overlap(simulate(n, initial, compact)) < 1-tol-1e-9 or
            abs(after["value"]-before["value"]) > tol+1e-6):
        compact, after = gates, before
    ops = schedule(compact, coupling)
    ideal = overlap(evolve(initial, n, ops, coupling, 0))
    if not math.isfinite(ideal) or ideal < 1-tol-1e-9:
        raise ValueError("混合演化校验失败")
    return dict(before=before, after=after, gates=compact, peak_bond=peak,
                initial=body["resources"]["initial"], n=n, mhz=coupling, bias=bias,
                tolerance=tol, operations=ops, zz_us=sum(op[3] for op in ops if op[0]=="zz"),
                ideal=ideal, biased=overlap(evolve(initial, n, ops, coupling, bias)))
