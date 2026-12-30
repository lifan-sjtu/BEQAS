"""Recompute paired estimates from the saved scores."""
from pathlib import Path
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt

out = Path("docs/v5")
df = pd.read_csv(out/"runs.csv")
keys = ["task","n","budget","seed"]
assert len(df)==840 and (df.spent==df.budget).all()
assert not df.duplicated(keys+["method"]).any()
assert df.groupby(keys).method.nunique().eq(7).all()
metrics = ["ideal","noisy","drop","size","depth","two","cost","zz_us"]
for name, columns in [("cells",["task","n","budget","method"]),("overall",["task","method"])]:
    summary = df.groupby(columns)[metrics].mean()
    summary["sd_noisy"] = df.groupby(columns).noisy.std()
    summary.to_csv(out/(name+".csv"))
rows = []
fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
for col, (task,d) in enumerate(df.groupby("task")):
    for metric in metrics:
        x = d.pivot(index=keys,columns="method",values=metric)
        for m in x.columns.drop("full"):
            diff = (x.full-x[m]).groupby("seed").mean()
            half = t.ppf(.975,9)*diff.sem()
            rows.append([task,metric,m,diff.mean(),diff.mean()-half,diff.mean()+half])
    for m,s in d.groupby("method"):
        y = s.groupby("n").noisy.mean()
        axes[0,col].plot(y.index,y,"o-",label=m)
        axes[1,col].scatter(s["size"].mean(),s.noisy.mean(),label=m,s=55)
    axes[0,col].set(title={"cut":"Ring MaxCut","chain":"Weighted ZZ chain"}[task],
                    xticks=[4,6,8],xlabel="Qubits",ylabel="Noisy score")
    axes[1,col].set(xlabel="Mean logical gates",ylabel="Noisy score")
    for ax in axes[:,col]:
        ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8,ncol=2)
fig.savefig(out/"results.png",dpi=150)
effects = pd.DataFrame(rows,columns=["task","metric","baseline","delta","lo","hi"])
effects.to_csv(out/"effects.csv",index=False)
print(effects.query("metric=='noisy' or (metric=='size' and baseline=='unpruned')").round(5).to_string(index=False))
print(df.query("method=='full'").groupby(["task","n"]).noisy.mean())
