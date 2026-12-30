"""QuantumTaskSpec v1. No agent or network dependency."""
import math


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(raw):
    require(not raw["issue"], raw["issue"])
    n = raw["n"]
    require(type(n) is int and 2<=n<=8, "需要 2–8 个比特")
    if raw["decoder"] in ("state","distribution","hamiltonian"):
        from experiments.objectives import SampledObjective
        kind = raw["decoder"]
        if kind=="hamiltonian":
            obj = dict(type=kind,direction=raw["direction"],offset=raw["offset"],
                       terms=[[float(v),w] for v,w in (line.split() for line in raw["terms"].splitlines())])
        else:
            target = raw["terms"]
            obj = dict(type=kind,target=target if kind=="state" else list(map(float,target.replace(","," ").split())))
        task = dict(version=2,n_qubits=n,objective=obj)
        SampledObjective(task)
        return task
    terms = []
    for line in raw["terms"].strip().splitlines():
        coefficient, word = line.split()
        terms.append([float(coefficient),word])
    task = dict(version=1,n_qubits=n,measurement="Z"*n,
                objective=dict(type="diagonal_ising",direction=raw["direction"],
                               offset=raw["offset"],terms=terms),
                decoder=dict(type=raw["decoder"],graph=raw["graph"] or ""))
    compile_task(task)
    return task


def compile_task(task):
    from experiments.graph import model
    require(set(task)=={"version","n_qubits","measurement","objective","decoder"} and task["version"]==1,
            "仅接受 v1 任务，不能夹带资源、答案或代码")
    n = task["n_qubits"]
    require(type(n) is int and 2<=n<=8 and task["measurement"]=="Z"*n,"请核对比特数和 Z 测量基")
    dec, obj = task["decoder"],task["objective"]
    require(set(dec)=={"type","graph"} and isinstance(dec["graph"],str),"解码器格式错误")
    require(set(obj)=={"type","direction","offset","terms"} and obj["type"]=="diagonal_ising"
            and obj["direction"] in ("min","max"),"仅支持对角 Ising 目标 min/max")
    sign = -1 if obj["direction"]=="min" else 1
    def number(v):
        require(type(v) in (int,float) and math.isfinite(v) and abs(v)<=1e8,"系数非法")
        return sign*v
    weights = {():number(obj["offset"])}
    require(isinstance(obj["terms"],list) and 1<=len(obj["terms"])<=36,"请提供 1–36 个非恒等项")
    for value, word in obj["terms"]:
        require(isinstance(word,str) and len(word)==n and set(word)<=set("IZ") and 1<=word.count("Z")<=2,
                "每项须为等长 I/Z 串，含一个或两个 Z")
        idx = tuple(i for i,x in enumerate(word) if x=="Z")
        require(idx not in weights and value!=0,"请合并重复项并去除零项")
        weights[idx] = number(value)
    if dec["type"]=="binary":
        require(not dec["graph"],"binary 不需要边表")
        edges = []
    else:
        edges,_,ref = model(dec["type"],n,dec["graph"])
        expected = {tuple(indices):v for v,*indices in ref}
        require(weights.keys()==expected.keys() and all(math.isclose(weights[k],v,rel_tol=1e-12,abs_tol=1e-12)
                for k,v in expected.items()),"模型与问题边不一致，请检查常数、系数、方向和编号")
    # Maximize signed objective. Expand Z_i = 1 - 2 x_i.
    q = {}
    for indices,v in weights.items():
        q[()] = q.get((),0)+v
        for i in indices:
            q[i,] = q.get((i,),0)-2*v
        if len(indices)==2:
            q[indices] = 4*v
    return edges, [[v,*k] for k,v in q.items() if v or not k], [[v,*k] for k,v in weights.items()]


def configuration(task, resources):
    require(resources.get("method", "M2") in ("M2", "V4", "V5"), "未知搜索方法")
    if "device" in resources or "slack" in resources:
        device = resources.get("device", {})
        bounds = dict(mhz=(.001,1000),bias=(-.5,.5),p1=(0,1),p2=(0,1),
                      readout=(0,.5),coherence=(.001,1e8))
        require(resources.get("method")=="V5" and isinstance(device,dict) and
                all(k in bounds and type(v) in (float,int) and bounds[k][0]<=v<=bounds[k][1]
                    for k,v in device.items()) and type(resources.get("slack",0)) in (float,int)
                and 0<=resources.get("slack",0)<=1,"V5 硬件参数或容差无效")
    if "adaptive" in resources or "profile" in resources:
        require(resources.get("method")=="V5" and type(resources.get("adaptive",False)) is bool
                and resources.get("profile","manual") in ("manual","guadalupe"),"V5 策略或校准配置无效")
    require(set(resources)-{"steps","method","device","slack","profile","adaptive"}=={"seed","budget","limit","depth","edges","gates","initial"},
            "资源配置字段不完整或含额外字段")
    require(all(type(resources[k]) is int for k in ("seed","budget","limit","depth")),"资源数值必须为整数")
    require(isinstance(resources["gates"],list) and isinstance(resources["edges"],list),"门集和连接必须为列表")
    if resources.get("profile")=="guadalupe":
        require(all(abs(a-b)==1 for a,b in resources["edges"]),"Guadalupe 校准仅支持相邻线形连接")
    n = task["n_qubits"]
    require(type(resources.get("steps",1)) is int and 1<=resources.get("steps",1)<=3 and
            500<=resources["budget"]<=100000 and 0<=resources["seed"]<=999999 and
            1<=resources["depth"]<=32 and 0<=resources["limit"]<=64,"资源超出范围")
    require(isinstance(resources["initial"],str),"初态应为字符串")
    dec = task.get("decoder",{})
    return dict(resources,n=n,kind=dec.get("type",task["objective"]["type"]),graph=dec.get("graph",""),task=task)
