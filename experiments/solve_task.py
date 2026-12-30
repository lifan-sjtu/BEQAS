"""Offline CLI: python -m experiments.solve_task TASK RESOURCES OUTPUT."""
import json
import sys
from pathlib import Path
from experiments.tasks import configuration, pack
from experiments.objectives import SampledObjective
from experiments.synthesis import TWO, resources as count_resources
from beqas.search.unified import search
from collections import Counter
import time


def execute(task, resources, folder):
    config = configuration(task,resources)
    start = time.perf_counter()
    if config.get("method") == "V5":
        from experiments.device import Device
        obj = Device(task)
    else:
        obj = SampledObjective(task)
    final,ledger,trace,events = search(obj,config,*obj.space(config))
    gates = final.circuit
    d,k = count_resources(gates,obj.n)
    lines = ["OPENQASM 2.0;",'include "qelib1.inc";',f"qreg q[{obj.n}];",
             "// Supplied input q0 first: "+config["initial"]]
    for name,a,b in gates:
        op = f"{name}({b})" if name.startswith("r") else name
        lines.append(f"{op} q[{a}]" + (f",q[{b}]" if name in TWO else "") + ";")
    costs = Counter()
    for ev in events:
        costs[ev["purpose"]] += sum(ev["allocation"].values())
    result = dict(config=config,gates=gates,depth=d,two=k,spent=ledger.spent,final=ledger.spent_final,
                  events=events,costs=costs,trace=trace,mean=final.score,confirmed=final.score*obj.sign,
                  groups=[g.basis if obj.kind!="state" else "projection" for g in obj.groups],
                  group_counts=final.counts,counts=final.counts["g0"],qasm="\n".join(lines),
                  seconds=time.perf_counter()-start,engine="V4-QA-SPSA" if config.get("method") == "V4" else "M2-SPSA",**obj.diagnostics(final))
    if config.get("method") == "V5":
        from experiments.device import CAL
        result.update(engine="V5.1 · 自适应" if obj.adaptive else "V5 · Pareto", archive=final.archive,
                      route=obj.route, local_trials=obj.local, phase_only=obj.invisible,
                      calibration=CAL if obj.calibrated else None,
                      device=obj.hw, pulses=obj.pulses(gates),
                      analog_trials=obj.analog, mps_trials=obj.trials, removed=obj.removed)
    folder.mkdir(parents=True,exist_ok=False)
    ledger.write_csv(folder/"budget.csv")
    (folder/"design.qasm").write_text(result["qasm"],encoding="utf8")
    for key,value in (("task",task),("resources",resources),("design",result)):
        (folder/(key+".json")).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    return result


if __name__=="__main__":
    if len(sys.argv)==2:
        body = json.load(sys.stdin)
        execute(body["task"],body["resources"],Path(sys.argv[1]))
    else:
        task,resources,folder = map(Path,sys.argv[1:])
        spec = json.loads(task.read_bytes())
        if "version" not in spec:
            spec = pack(spec)
        d = execute(spec,json.loads(resources.read_bytes()),folder)
        print({k:d.get(k) for k in ("confirmed","bits","value","optimum","probability","mean","depth","two","spent")})
