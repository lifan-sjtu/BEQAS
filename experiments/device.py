"""Switchable ZZ device simulator. Native pulses have a portable CX-Rz-CX encoding."""
import math
import json
from pathlib import Path
import numpy as np
from experiments.hybrid import evolve, prune, schedule
from experiments.objectives import SampledObjective
from experiments.synthesis import resources

DEFAULT = dict(mhz=1., bias=.02, p1=.001, p2=.015, readout=.01, coherence=80.)
CAL = json.loads(Path(__file__).with_name("guadalupe.json").read_bytes())


class Device(SampledObjective):
    def space(self, cfg):
        self.cfg = cfg
        self.hw = {**DEFAULT, **cfg.get("device", {})}
        self.mode = cfg.get("ablation","full")
        self.calibrated = cfg.get("profile")=="guadalupe"
        self.stress = 1.
        self.local = self.invisible = 0
        self.diagonal = self.kind=="distribution" or (self.kind in ("hamiltonian","diagonal_ising")
                         and all(set(g.basis)<=set("ZI") for g in self.groups))
        self.adaptive = cfg.get("adaptive",False)
        self.route = "digital" if (self.mode=="digital" or
                      (self.adaptive and self.diagonal and self.mode!="fixed")) else "hybrid"
        self.trials = self.removed = self.analog = 0
        return super().space(cfg)

    def propose(self, parent, mutate, rng):
        c = self.cfg
        self.discrete = False
        if (self.route != "digital" and c["edges"] and {"cx","rz"} <= set(c["gates"])
                and rng.random() < .35):
            a,b = c["edges"][int(rng.integers(len(c["edges"])))]
            # Continuous duration is trained through the middle angle by SPSA.
            block = (("cx",a,b),("rz",b,float(rng.uniform(.1,math.pi))),("cx",a,b))
            i = int(rng.integers(len(parent)+1))
            child = parent[:i]+block+parent[i:]
            depth,two = resources(child,self.n)
            if depth <= c["depth"] and two <= c["limit"]:
                self.analog += 1
                self.invisible += int(all(g[0] in ("rz","s","t","z","x","y","cx","cz","swap")
                                          for g in parent[i:]))
            else:
                child = mutate(parent,rng)
        elif (self.adaptive and self.diagonal and self.mode!="generic"
              and {"x","ry"} & set(c["gates"]) and rng.random()<.65):
            # Explore the bit-string neighbourhood without querying the graph or exact optimum.
            flip = "x" if "x" in c["gates"] else "ry"
            angle = None if flip=="x" else math.pi
            if rng.random()<.8 and all(g[0]==flip and g[2]==angle for g in parent):
                active = {g[1] for g in parent}
                active.symmetric_difference_update([int(rng.integers(self.n))])
            else:
                active = set(np.flatnonzero(rng.random(self.n)<.5))
            child = tuple((flip,int(q),angle) for q in sorted(active))
            self.local += 1
            self.discrete = True
        else:
            child = mutate(parent,rng)
        if self.mode != "unpruned" and child:
            self.trials += 1
            compact,_ = prune(self.initial,self.n,child,0)
            self.removed += len(child)-len(compact)
            child = tuple(compact)
        return child

    def pulses(self, gates):
        ops, i = [], 0
        while i < len(gates):
            g = gates[i]
            if (self.route != "digital" and g[0]=="cx" and i+2<len(gates)
                    and gates[i+2]==g and gates[i+1][:2]==("rz",g[2])):
                angle = gates[i+1][2] % (2*math.pi)
                ops.append(["zz",g[1],g[2],angle/(4*math.pi*self.hw["mhz"])])
                i += 3
            else:
                ops.extend(schedule([g],self.hw["mhz"]))
                i += 1
        return ops

    def cost(self,gates):
        ops = self.pulses(gates)
        zz = [op[3] for op in ops if op[0]=="zz"]
        d,k = resources(gates,self.n)
        return dict(cost=len(gates)+d+2*k+len(ops)+sum(zz),
                    depth=d,two=k,blocks=len(zz),zz_us=sum(zz),size=len(gates))

    def probabilities(self,gates,group,noisy):
        h = self.hw
        ops = self.pulses(gates)
        zz = [op[3] for op in ops if op[0]=="zz"]
        p = 1.
        if noisy and self.calibrated:
            for op in ops:
                q = CAL["qubits"][op[1]]
                if op[0]=="zz":
                    err = CAL["cx"][f"{op[1]}-{op[2]}"]
                    t2 = min(q["t2_us"], CAL["qubits"][op[2]]["t2_us"])
                    p *= math.exp(-self.stress*op[3]/t2)
                else:
                    err = 0 if op[0]=="rz" else q["sx"]
                p *= max(0.,1-self.stress*err)
        elif noisy:
            p = ((1-h["p1"])**(len(ops)-len(zz))*(1-h["p2"])**len(zz)
                 *math.exp(-sum(zz)/h["coherence"]))
        for q,basis in enumerate(group.basis):
            if basis=="Y":
                ops.append(["rz",q,-math.pi/2])
            if basis in "XY":
                ops.append(["h",q,None])
        v = evolve(self.initial,self.n,ops,h["mhz"],self.stress*h["bias"] if noisy else 0)
        if self.kind=="state":
            hit = min(1.,abs(np.vdot(self.target,v))**2)*p+(1-p)/len(v)
            probs = np.array([hit,1-hit])
        else:
            probs = p*abs(v)**2+(1-p)/len(v)
        if noisy and (self.calibrated or h["readout"]):
            t = probs.reshape([2]*int(math.log2(len(probs))))
            for j in range(t.ndim):
                rate = CAL["qubits"][j]["readout"] if self.calibrated else h["readout"]
                rate = min(.5,self.stress*rate)
                t = (1-rate)*t+rate*np.flip(t,j)
            probs = t.ravel()
        return probs/probs.sum()

    def draw(self,gates,group,shots,rng,noisy):
        probs = self.probabilities(gates,group,noisy)
        if self.kind=="state":
            hit = int(rng.binomial(shots,probs[0]))
            return {"hit":hit,"miss":shots-hit}
        return {format(i,f"0{self.n}b"):int(v) for i,v in enumerate(rng.multinomial(shots,probs)) if v}

    def sample(self,circuit,group,shots,rng):
        return self.draw(circuit,group,shots,rng,False)
