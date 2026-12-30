# BEQAS

## V5.1 自适应搜索与硬件校准

[成果报告](docs/v51/report.md) · [2,430 次运行](docs/v51/runs.csv) · [校准摘录](experiments/guadalupe.json) · [配对区间](docs/v51/effects.csv)

在工作台选择 V5，再选择「V5.1 · 按目标自适应」和「IBM Guadalupe · 2021-04-20」，拓扑使用双向线形。命令行资源中设置 `"method":"V5","adaptive":true,"profile":"guadalupe"`。省略 adaptive 和 profile 可复现原 V5 手动模式。校准模式使用历史快照的 SX、CX、T2 和读出数据，连续 ZZ 误差使用代理值，耦合和偏差仍由用户指定。

V5.1 在两类最大割上采用数字提案和短批次，在链态上保留混合演化。带噪绝对得分超过 V4，但相对理想输出的损失也更大。详细假设、负结果和复现命令见报告。

## V5 核心搜索与带噪对照

[成果报告和图表](docs/v5/report.md) · [840 次运行](docs/v5/runs.csv) · [配对分析](docs/v5/effects.csv)

在工作台的资源设置里选择「V5 · 混合演化与 Pareto」。启用 CX、Rz 和硬件连接以搜索连续 ZZ 段。设置耦合、噪声和理想分数容差后求解。候选表可打开编辑副本或下载已选物理脉冲，QASM 仍使用数字等价形式。V5 模拟噪声，未连接真机。

命令行沿用 `python -m experiments.solve_task TASK RESOURCES OUTPUT`。资源 JSON 增加 `"method":"V5"`，可选 `"slack":0.02` 和 `"device":{"mhz":1,"bias":0.02,"p1":0.001,"p2":0.015,"readout":0.01,"coherence":80}`。V5 核心搜索的双路采样与下方独立编辑工具分开。

## 张量网络精简与数字–模拟编译

运行工作台，打开 [Bell 示例](http://127.0.0.1:8765/tasks?task=demo-bell) 或自己的 M2 / V4 结果。进入「手动编辑」，在画布下方展开「张量网络精简与数字–模拟编译」，设置容差、耦合和偏差，点击「精简并模拟」。更短的线路自动应用到可撤销的副本，原始结果和测量账本保留。可分别下载数字 QASM 与混合序列 JSON。

- MPS 用 SVD 建立前缀张量，把原输出沿保留的后缀反向演化，尝试删除连续两个或单个门。只接受相对原输出失真 1−F 不超过容差的删除。DeepQuantum 再核对输出态和任务指标，指标绝对差超过容差加 10⁻⁶ 时回退。默认容差 0，允许浮点误差。该过程依赖指定初态，只做局部精简，不能保证全局最短或对所有输入等价。
- 数字–模拟序列假设硬件提供独立开关的对称 ZZ 耦合与理想局部门 H、Rz。按 H/ℏ = 2πJ ZZ 做演化，每段持续 1/(8J) 微秒，J 以 MHz 计。CZ 用一段 ZZ 与两个 Rz 实现，CX 额外使用两个 H，SWAP 需三段。JSON 中 zz 数组依次为操作名、两个比特和持续微秒数，bias 为相对偏差。累计耦合时间不含控制脉冲时间。
- 数字门集和深度限制作用于精简后的逻辑线路。物理分解另需上述控制能力。理想和带偏差保真度均以精简前的副本为参照，与目标态保真度分开。仅模拟统一的静态耦合偏差，未建模退相干、串扰或读出误差。后处理不参与搜索，不使用额外 shots，也不代表真机复测。

测试用 `python -m pytest -q`。工作台启动且已安装 playwright-core 后，运行 `node tests/hybrid.cjs` 验证 Edge 中的精简、模拟、下载和撤销。

## 统一量子线路工作台

在项目根目录激活 deqas，运行 `python -m experiments.studio`，访问 [本地工作台](http://127.0.0.1:8765/tasks)。

1. **题目分析**　输入问题或填入示例。点击「分析题目」，核对 Agent 的解释和标准化任务。
2. **资源限制**　确认模型，指定初态、预算、深度、门集和硬件连接。点击「开始求解」。
3. **求解结果**　查看原始线路、独立复测和实际消耗。展开报告可查看收敛过程和预算明细。
4. **手动编辑**　在副本里调整门和参数，比较模拟指标。可随时返回原始结果。

![题目分析](docs/question.png)

![线路编辑与对比](docs/workbench.png)

进入手动编辑后选门，点击目标线上的「＋」追加，或从门栏拖到目标线，左右移动改变执行顺序，上下移动改变比特。空位自动紧排。点击门可修改角度或双比特连线，拖到删除区可移除。副本遵守原记录的资源限制，支持撤销、还原和 QASM 下载。同页切换记录可找回副本，刷新页面会清空。

对比表对两条线路使用同一初态做理想模拟，分别报告保真度、分布相似度、能量或最优解概率。编辑不追加 shots。原始搜索、预算和独立复测保存在折叠报告里。

浏览器回归测试需启动本地服务并安装 Edge 和 Node.js。在项目目录执行 `npm install --no-save --package-lock=false playwright-core`，再运行 `node tests/workbench.cjs` 和 `node tests/editor.cjs`。

完整流程测试 `node tests/workflow.cjs` 会调用已登录的 Codex CLI 分析 Bell 态示例并运行本地求解器。设置环境变量 `BEQAS_GRAPH=1` 可改测六节点最大割。测试会使用模型额度并写入本地结果。

可从右上角打开历史记录或样例，直接查看结果和复用配置。QASM 只表示线路变换，输入态和测量设置见 JSON。

Agent 可选。仅点击建模时，题目才发给本机登录的 Codex CLI 或用户选择的 Chat Completions 服务。请核对原题与模型，特别是图边是否遗漏。独立求解器不需要模型凭据。只在本机使用该开发服务。

### 离线复现

```powershell
python -m experiments.solve_task configs/maxcut6.task.json configs/resources6.json results/tasks/replay01
python -m experiments.solve_task configs/pauli.task.json configs/resources2.json results/tasks/replay02
python -m experiments.solve_task configs/bell.task.json configs/resources2.json results/tasks/replay03
python -m experiments.solve_task configs/distribution.task.json configs/resources2.json results/tasks/replay04
```

输出目录须为新目录。每次保存 task.json、resources.json、design.json、design.qasm、budget.csv。详见[统一引擎说明与实验记录](docs/unified.md)。早期 120 次 Ising 实验和下方基线 CLI 仍按原冻结协议运行，不用于证明新版性能。

## 环境

```powershell
conda create -n deqas python=3.11 pip -y
conda activate deqas
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
```

若 PowerShell 尚未初始化 Conda，也可用 `conda run -n deqas <命令>`。

## 快速运行

先用小预算验证完整链路：

```powershell
conda run -n deqas python -m experiments.run --config configs/smoke2.yaml --seed 42
```

运行 4 比特主配置：

```powershell
conda run -n deqas python -m experiments.run --config configs/ising4.yaml --seed 42
```

对照/消融可通过 `--method B0|B1|B2|M1|M2|A1|C1` 切换。C1 在两条 SPSA 精修过的不同结构候选间做门序前缀/后缀交叉，然后沿用 M2 的 SPSA 和 shots 评价；早期候选不足时回退到单亲变异。每次运行在 `results/` 下保存：解析后的配置、逐事件日志、预算账本、冻结线路 QASM/JSON、有限 shots 与离线精确指标、收敛图和依赖版本。

批量公平对照：

```powershell
conda run -n deqas python -m experiments.batch --config configs/ising4.yaml --methods B0 B1 B2 M1 M2 A1 C1 --seeds 0 1 2
conda run -n deqas python -m experiments.summarize --root results
```

C1 与 M2 的配对实验、离线误差和资源比较步骤见 [C1 交叉实验流程](docs/crossover-experiment.md)。

## 已实现范围

- P0：变长线路编码、合法性/深度/CNOT 约束、DeepQuantum 有限 shots 后端、QWC 分组、组内协方差统计、统一幂等预算账本、缓存隔离与独立精确诊断。
- P1：固定 Ansatz VQE（B0）、随机结构搜索（B1）、均匀预算演化（B2）、SPSA 与稳定 gate ID 参数继承。
- P2：不确定性感知追加测量（M1）、组间方差分配（M2）、关闭继承消融（A1）。
- P3：C1 SPSA 精修候选门块交叉（M2 的配对消融）；它不更改工作台 `/tasks` 当前的统一求解器。
- 统一求解器：同一 `Objective` 接口支持 Hamiltonian、目标量子态和目标概率分布；M2 动态预算与 SPSA 参数优化直接集成在 `experiments.solve_task`，无需模型 Agent。
- 工作台：`python -m experiments.studio` 提供任务配置、线路/图可视化、冻结后独立诊断、预算账本、搜索曲线和运行历史。界面采用实验记录风格，支持悬浮提示、点击跳转、门/节点/事件/SPSA 详情、`?task=` 深链、记录过滤和复制；界面设计参考见 `skills/ui/`。
- 工程交付：统一 CLI、JSONL/CSV/QASM/图表输出、核心测试、配置与参考仓库审计。

M3 自适应变异、H2、噪声和真实硬件属于任务书中的可选扩展，本版未把它们标为已完成。

## 设计边界

搜索包不会导入 `beqas.analysis.exact`。DeepQuantum 后端内部可以从状态向量构造有限 shots 随机样本，但只向上层返回计数，搜索器无法读取概率或精确期望值。最终确认在选择冻结后进行，禁用历史缓存，且确认结果不触发重新选择。

详细说明见 [设计文档](docs/design.md)、[参考仓库审计](docs/reference-audit.md) 与[双规模实际预检结果](docs/preflight-results.md)。

