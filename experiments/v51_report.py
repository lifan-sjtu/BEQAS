"""Audit the V5.1 paired matrix, then produce summaries and uncertainty intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt

out = Path("docs/v51")
d = pd.read_csv(out/"runs.csv")
dims = ["task","n","budget","seed","method"]
methods = ["V4","V5","fixed","generic","large","digital","blind","unpruned","adaptive"]
tasks = ["cut","weighted","chain"]
expected = pd.MultiIndex.from_product([tasks,[4,6,8],[1280,3840,7680],range(10),methods],names=dims)
assert d.set_index(dims).index.sort_values().equals(expected.sort_values())
assert (d.spent==d.budget).all() and (d.depth<=14).all() and (d.two<=16).all()
assert d[["ideal","noisy","stressed"]].apply(lambda x:x.between(-1e-9,1+1e-9)).all().all()
assert not d.query("task!='chain' and method=='adaptive'").analog_trials.any()
assert d.query("task=='chain' and method in ['V5','adaptive']").groupby(["n","budget","seed"]).gates.nunique().eq(1).all()
metrics = ["ideal","noisy","stressed","drop","size","depth","two","cost","screens",
           "local","analog_trials","invisible","removed"]
for name, group in [("overall",["task"]),("cells",["task","n","budget"]),
                    ("sizes",["task","n"]),("budgets",["task","budget"])]:
    s = d.groupby(group+["method"])
    summary = s[metrics].mean()
    summary["sd_noisy"] = s.noisy.std()
    summary.to_csv(out/(name+".csv"))
effects = []
fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
for j,task in enumerate(tasks):
    df = d[d.task==task]
    for metric in metrics:
        x = df.pivot(index=["n","budget","seed"],columns="method",values=metric)
        for m in methods[:-1]:
            z = (x.adaptive-x[m]).groupby("seed").mean()
            half = t.ppf(.975,9)*z.sem()
            effects.append([task,metric,m,z.mean(),z.mean()-half,z.mean()+half])
    for method in ["V4","V5","generic","adaptive"]:
        g = df[df.method==method]
        for i,b in enumerate(["budget","n"]):
            y = g.groupby(b)["noisy" if i==0 else "size"].mean()
            axes[i,j].plot(y.index,y,"o-",label=method,alpha=.85)
            axes[i,j].set_xticks(y.index)
    axes[0,j].set(title=["Ring MaxCut","Weighted MaxCut","ZZ chain"][j],
                  xlabel="Shots",ylabel="Calibrated model score")
    axes[1,j].set(xlabel="Qubits",ylabel="Logical gates")
    for ax in axes[:,j]:
        ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8,ncol=2)
fig.savefig(out/"results.png",dpi=140)
e = pd.DataFrame(effects,columns=["task","metric","baseline","delta","lo","hi"])
e.to_csv(out/"effects.csv",index=False)
print(d.groupby(["task","method"])[metrics].mean().round(4).to_string())
print(e.query("metric=='noisy'").round(5).to_string(index=False))
