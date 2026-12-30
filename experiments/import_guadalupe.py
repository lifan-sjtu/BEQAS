"""Extract numerical facts from the pinned Qiskit IBM Runtime wheel."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

wheel = Path("results/qiskit_ibm_runtime-0.40.1-py3-none-any.whl")
source = "qiskit_ibm_runtime/fake_provider/backends/guadalupe/props_guadalupe.json"
with ZipFile(wheel) as z:
    raw = z.read(source)
p = json.loads(raw)
path = [0,1,2,3,5,8,11,14]
def lookup(items,name):
    return next(i["value"] for i in items if i["name"]==name)

def gate(name,indices):
    return next(i["parameters"] for i in p["gates"] if i["gate"]==name and i["qubits"]==indices)

data = dict(source=source, package=wheel.name, sha256=hashlib.sha256(raw).hexdigest(),
            backend=p["backend_name"], date=p["last_update_date"], path=path,
            qubits=[dict(sx=lookup(gate("sx",[i]),"gate_error"),
                         readout=lookup(p["qubits"][i],"readout_error"),
                         t2_us=lookup(p["qubits"][i],"T2")) for i in path],
            cx={f"{a}-{b}":lookup(gate("cx",[path[a],path[b]]),"gate_error")
                for a in range(8) for b in range(8) if abs(a-b)==1})
Path("experiments/guadalupe.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
