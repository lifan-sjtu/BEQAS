"""Rebuild formal results from frozen decisions and ledger entries."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.formal import root, methods
from beqas.analysis.exact import hamiltonian_matrix
from beqas.quantum import ising_hamiltonian
from beqas.circuits import Genome, build_circuit


@lru_cache(None)
def reference(n):
    matrix = hamiltonian_matrix(ising_hamiltonian(n))
    return matrix, float(np.linalg.eigvalsh(matrix)[0])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def analyze(path):
    metrics = path / "metrics.json"
    row = read(metrics)
    n, m, s = row["n_qubits"], row["method"], row["seed"]
    assert path.name == f"n{n}_{m}_{s}"
    ledger = pd.read_csv(path / "budget.csv")
    events = list(map(json.loads, (path / "events.jsonl").read_text(encoding="utf8").splitlines()))
    measurements = [e for e in events if e["type"] == "measurement"]
    paid = ledger.iloc[1::2]
    budget = row["budget_limit"]
    assert ledger.iloc[::2].request_id.tolist() == paid.request_id.tolist()
    assert paid.request_id.is_unique and paid.action.eq("commit").all()
    assert paid.charged_shots.tolist() == [e["shots"] for e in measurements]
    assert paid.spent_after.tolist() == [e["spent"] for e in measurements]
    assert (ledger.spent_after + ledger.pending_after).max() <= budget
    assert paid.pending_after.eq(0).all() and paid.charged_shots.sum() == row["shots_spent"]
    assert paid[paid.phase=="final"].charged_shots.sum() == row["shots_final"] == budget // 10
    decisions = [e for e in events if e["type"] == "selection_decision"]
    assert decisions[-1]["incumbent_genome"] == read(path/"best_circuit.json")["genome"]
    matrix, ground = reference(n)
    cache = {}
    trace = []
    for event in decisions:
        genome = Genome.from_dict(event["incumbent_genome"])
        key = genome.parameter_hash()
        if key not in cache:
            state = build_circuit(genome)().detach().numpy().flatten().astype(complex)
            cache[key] = float(np.vdot(state, matrix @ state).real / np.vdot(state,state).real)
        trace.append((event["spent"], cache[key]-ground))
    np.savetxt(path/"trajectory.csv", trace, delimiter=",", header="shots,error", comments="")
    row.update(offline_status="complete", exact_ground_energy=ground, exact_circuit_energy=cache[key],
               energy_error=trace[-1][1], refinements=sum(e["type"]=="refinement_decision" for e in events),
               eliminations=sum(e["eliminated"] for e in decisions), utilization=row["shots_spent"]/budget)
    metrics.write_text(json.dumps(row,indent=2),encoding="utf8")
    return row


def collect():
    rows = [analyze(root/f"n{n}_{m}_{s}") for n in (4,6) for m in methods for s in range(10)]
    data = pd.DataFrame(rows)
    checkpoints = data.groupby("n_qubits").shots_search.transform("min")
    data["checkpoint"] = checkpoints
    data["checkpoint_error"] = [at_budget(r) for r in data.itertuples()]
    data.to_csv(root/"summary.csv",index=False)
    groups = data.groupby(["n_qubits","method"])
    stats = groups.energy_error.agg(["mean","std","median","min","max"])
    for q in (.25,.75):
        stats[str(q)] = groups.energy_error.quantile(q)
    stats.join(groups[["confirmed_energy","confirmed_standard_error","shots_spent","shots_unused","depth",
                       "cnot_count","parameter_count","candidates_evaluated","search_seconds","refinements",
                       "eliminations","utilization"]].mean()).to_csv(root/"statistics.csv")
    wide = data.pivot(index=["n_qubits","seed"],columns="method",values="energy_error")
    pairs = pd.DataFrame({a+"-"+b:wide[a]-wide[b] for a,b in
                          [("M1","B2"),("M2","M1"),("M2","A1"),("M2","B0"),("M2","B1"),("M2","B2")]})
    pairs.to_csv(root/"paired.csv")
    print(stats.round(4))
    print(pairs.groupby(level=0).mean().round(4))
    print((pairs<0).groupby(level=0).sum())
    return data, pairs


def at_budget(r):
    path = root/f"n{r.n_qubits}_{r.method}_{r.seed}/trajectory.csv"
    points = pd.read_csv(path)
    return points.loc[points.shots<=r.checkpoint,"error"].iloc[-1]


def plots(data, pairs):
    colors = ["#7257a5","#657789","#d78b23","#2774ba","#00856c","#bb495d"]
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    for kind in ("convergence","errors","ablation","resources"):
        fig, axes = plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
        for n, ax in zip((4,6),axes):
            frame = data[data.n_qubits==n]
            limit = int(frame.budget_limit.iloc[0])
            ax.set_title(f"{n} qubits   /   {limit:,} shots",loc="left")
            ax.grid(axis="y",alpha=.2)
            ax.set_axisbelow(True)
            if kind=="convergence":
                grid = np.linspace(512,limit*.9,250)
                for m,c in zip(methods,colors):
                    lines = []
                    stops = []
                    for s in range(10):
                        x,y = np.loadtxt(root/f"n{n}_{m}_{s}/trajectory.csv",delimiter=",",skiprows=1).T
                        lines.append(y[np.searchsorted(x,grid,side="right")-1])
                        stops.append(x[-1])
                    avg = np.mean(lines,axis=0)
                    ax.plot(grid,avg,color=c,label=m)
                    i = np.searchsorted(grid,np.median(stops))
                    ax.scatter(grid[i],avg[i],color=c,s=24)
                ax.set(xlabel="Search shots (dot = median stop)",ylabel="Mean incumbent energy error")
                ax.legend(ncol=3,frameon=False)
            if kind=="errors":
                for i,(m,c) in enumerate(zip(methods,colors)):
                    values = frame[frame.method==m].energy_error
                    ax.boxplot(values,positions=[i],widths=.55,showfliers=False,medianprops={"color":"black"})
                    ax.scatter(i+np.linspace(-.16,.16,10),values,color=c,s=18)
                ax.set_xticks(range(6),methods)
                ax.set_ylabel("Final energy error")
            if kind=="ablation":
                ax.axhline(0,color="black",lw=.8)
                for i,(label,values) in enumerate(pairs.loc[n].iloc[:,:3].items()):
                    ax.scatter(i+np.linspace(-.14,.14,10),values,color=colors[i+3])
                    ax.plot([i-.22,i+.22],[values.mean()]*2,color="black",lw=2)
                ax.set_xticks(range(3),pairs.columns[:3])
                ax.set_ylabel("Paired error difference (bar = mean)")
            if kind=="resources":
                frame.groupby("method")[["depth","cnot_count","parameter_count"]].mean().loc[methods].plot.bar(
                    ax=ax,rot=0,color=colors[2:5])
                ax.legend(["Depth","CNOT","Parameters"],frameon=False)
                ax.set(xlabel="",ylabel="Mean count")
        fig.savefig(root/f"{kind}.png",dpi=180)
        plt.close(fig)


    history = [json.loads(line) for line in (root/"n6_M2_0/events.jsonl").read_text().splitlines()]
    history = [e for e in history if e["type"]=="selection_decision"]
    fig, axes = plt.subplots(3,1,figsize=(12,8),layout="constrained")
    for ax, event in zip(axes,[history[0],history[len(history)//2],history[-1]]):
        gates = event["incumbent_genome"]["gates"]
        for q in range(6):
            ax.hlines(-q,0,len(gates)+1,color="#b2c0cd",lw=1)
            ax.text(-.45,-q,f"q{q}",va="center")
        for i,g in enumerate(gates,1):
            q = g["qubits"]
            if len(q)==2:
                ax.plot([i,i],[-q[0],-q[1]],color="#23538a")
                ax.scatter(i,-q[0],color="#23538a",zorder=3)
                ax.text(i,-q[1],"⊕",ha="center",va="center",fontsize=17,color="#23538a")
            else:
                ax.text(i,-q[0],g["type"].upper(),ha="center",va="center",color="white",
                        bbox=dict(boxstyle="round",fc="#00856c",ec="none"))
        ax.set_title(f'M2   /   seed 0   /   {event["spent"]:,} search shots',loc="left")
        ax.axis("off")
    fig.savefig(root/"circuit.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plots(*collect())
