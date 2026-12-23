"""QuantumTaskSpec adapters and frozen diagnostics."""
import math
from itertools import product
import numpy as np
from beqas.analysis.exact import hamiltonian_matrix
from beqas.quantum import Hamiltonian, PauliTerm, MeasurementGroup, GroupStats, group_qwc
from experiments.synthesis import state, simulate, SINGLE, TWO, resources
from experiments.tasks import compile_task, require
from experiments.graph import decode, score


class SampledObjective:
    def __init__(self, task):
        n = self.n = task["n_qubits"]
        require(type(n)==int and 2<=n<=8,"比特数应为 2–8")
        self.task = task
        obj = task["objective"]
        self.kind = obj["type"]
        self.offset = 0.
        self.sign = 1
        if task["version"]==1:
            self.edges,self.qubo,self.ising = compile_task(task)
        else:
            require(task["version"]==2 and set(task)=={"version","n_qubits","objective"},"任务字段错误")
        if self.kind in ("diagonal_ising","hamiltonian"):
            require(set(obj)=={"type","terms","direction","offset"} and obj["direction"] in ("min","max")
                    and 1<=len(obj["terms"])<=128,"请检查 Hamiltonian")
            self.sign = -1 if obj["direction"]=="min" else 1
            self.direction = obj["direction"]
            self.raw_offset = float(obj["offset"])
            self.offset = self.raw_offset*self.sign
            raw_terms = tuple(PauliTerm(float(w),p) for w,p in obj["terms"])
            require(math.isfinite(self.offset) and all(not t.is_identity and abs(t.coefficient)<=1e8
                    for t in raw_terms),"恒等项请合并到常数")
            self.hamiltonian = Hamiltonian(n,raw_terms)
            self.groups = group_qwc(Hamiltonian(n,tuple(PauliTerm(t.coefficient*self.sign,t.pauli) for t in raw_terms)))
            require(self.groups,"至少需要一个非零项")
        else:
            require(set(obj)=={"type","target"},"目标格式错误")
            if self.kind=="state":
                self.target = state(obj["target"],n)
            elif self.kind=="distribution":
                v = np.asarray(obj["target"],float)
                require(v.shape==(2**n,) and np.all(v>=0) and np.isfinite(v.sum()) and v.sum()>0,
                        "需要 2^n 个非负权重且总和为正")
                self.target = v/v.sum()
            else:
                raise ValueError("未知目标")
            self.groups = (MeasurementGroup("g0","Z"*n,(PauliTerm(1,"Z"*n),)),)

    def sample(self,circuit,group,shots,rng):
        gates = list(circuit)
        for i,p in enumerate(group.basis):
            if p=="Y":
                gates.append(("rz",i,-math.pi/2))
            if p in "XY":
                gates.append(("h",i,None))
        vector = simulate(self.n,self.initial,gates)
        if self.kind=="state":
            yes = int(rng.binomial(shots,min(1.,abs(np.vdot(self.target,vector))**2)))
            return {"hit":yes,"miss":shots-yes}
        probs = abs(vector)**2
        return {format(i,f"0{self.n}b"):int(v) for i,v in enumerate(rng.multinomial(shots,probs/probs.sum())) if v}

    def summarize(self,counts):
        value,stats = self.offset,{}
        for group in self.groups:
            c = counts[group.group_id]
            stat = stats[group.group_id] = GroupStats(group.group_id)
            if self.kind in ("distribution","state"):
                stat.shots = sum(c.values())
                if self.kind=="state":
                    value = c["hit"]/stat.shots
                else:
                    value = sum(min(self.target[int(b,2)],v/stat.shots) for b,v in c.items())
            else:
                stat.update(c,group)
                value += stat.mean
        return float(value),stats

    def radius(self,g,s,delta):
        if self.kind=="distribution":
            # TV is a supremum over subsets; union-bound over 2^dimension subsets.
            return math.sqrt((len(self.target)*math.log(2)+math.log(2/delta))/(2*s))
        return (.5 if self.kind=="state" else g.bound)*math.sqrt(2*math.log(2/delta)/s)

    def space(self,c):
        n = self.n
        self.initial = state(c["initial"],n)
        allowed = sorted(set(c["gates"]))
        self.native_gates = set(allowed)
        links = sorted(set(tuple(e) for e in c["edges"]))
        require(set(allowed)<=SINGLE|TWO and all(type(i)==type(j)==int and 0<=i<n and 0<=j<n and i!=j
                for i,j in links),"请核对门集及有向连边")
        names = [g for g in allowed if g in SINGLE or (links and c["limit"])]
        require(names,"没有可用门")
        def legal(g):
            d,k = resources(g,n,set(allowed))
            return d<=c["depth"] and k<=c["limit"]
        starts = [()]
        for name in ("h","ry","rx"):
            if name in names:
                starts.append(tuple((name,i,None if name=="h" else math.pi/2) for i in range(n)))
        if len(starts)>1 and "cx" in names:
            for root in range(n):
                tree = [starts[1][root]]
                seen = {root}
                for _ in range(n-1):
                    link = next(((i,j) for i,j in links if i in seen and j not in seen),None)
                    if not link:
                        break
                    tree.append(("cx",*link))
                    seen.add(link[1])
                if len(seen)==n and legal(tree):
                    starts.append(tuple(tree))
                    break

        def mutate(parent,rng):
            # Occasional independent product-state restarts escape single-bit local optima.
            flips = [g for g in names if g in ("x","y","ry","rx")]
            if flips and rng.random()<.22:
                flip = str(rng.choice(flips))
                return tuple((flip,q,math.pi if flip.startswith("r") else None)
                             for q in range(n) if rng.random()<.5)
            for _ in range(32):
                g = list(parent)
                i = int(rng.integers(len(g)+1))
                name = str(rng.choice(names))
                if name in TWO:
                    gate = name,*links[int(rng.integers(len(links)))]
                else:
                    a = float(rng.choice([math.pi,-math.pi/2,math.pi/2,rng.normal(0,.15)]))
                    gate = name,int(rng.integers(n)),a if name.startswith("r") else None
                if i<len(g) and rng.random()<.45:
                    if rng.random()<.35:
                        g.pop(i)
                    else:
                        g[i] = gate
                else:
                    g.insert(i,gate)
                if legal(g):
                    return tuple(g)
            return parent
        return starts,mutate

    def diagnostics(self,final):
        if self.kind=="diagonal_ising":
            kind = self.task["decoder"]["type"]
            counts = final.counts["g0"]
            values = {}
            for b in map("".join,product("01",repeat=self.n)):
                v = score(b,self.qubo) if kind=="binary" else decode(b,kind,self.edges)
                if v is not None:
                    values[b] = v
            optimum = (min if kind=="cover" else max)(values.values())
            best = max((b for b in counts if b in values),
                       key=lambda b: (values[b]*(-1 if kind=="cover" else 1),counts[b]),default=None)
            hits = sum(counts[b] for b in counts if b in values and math.isclose(values[b],optimum,rel_tol=1e-12))
            return dict(bits=best,value=values.get(best),optimum=optimum,probability=hits/sum(counts.values()),
                        edges=self.edges,qubo=self.qubo,ising=self.ising)
        if self.kind=="hamiltonian":
            vector = simulate(self.n,self.initial,final.circuit)
            matrix = hamiltonian_matrix(self.hamiltonian)
            ideal = float(np.real(np.vdot(vector,matrix@vector))) + self.raw_offset
            eigenvalues = np.linalg.eigvalsh(matrix)
            optimum = float((eigenvalues[0] if self.direction=="min" else eigenvalues[-1]) + self.raw_offset)
            return dict(ideal=ideal,optimum=optimum,distance=abs(ideal-optimum))
        v = simulate(self.n,self.initial,final.circuit)
        if self.kind=="state":
            return dict(ideal=min(1.,float(abs(np.vdot(self.target,v))**2)))
        return dict(ideal=float(np.minimum(abs(v)**2,self.target).sum()),target=self.target.tolist())
