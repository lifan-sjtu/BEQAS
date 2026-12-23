# BEQAS

## 多起点候选池与动态预算分配 · 第三轮

[成果报告](docs/formal_v3/report.md) · [PDF](docs/formal_v3/BEQAS-report.pdf) · [Word](docs/formal_v3/BEQAS-report.docx) · [原始数据与复现](docs/formal_v3/README.md)

4、6、8 比特共 10,260 次运行。双学习版平均归一化误差从上轮的 0.69123 降至 0.45487，冻结原版为 0.36474，统一条件下的随机结构固定短包为 0.42511。结构学习与预算学习均未显示可靠的独立收益。工作台继续使用原求解器。

## 4、6、8 比特正式对照与消融 · 第二轮

[项目目标与成果报告](docs/formal_v2/report.md) · [PDF](docs/formal_v2/BEQAS-report.pdf) · [Word](docs/formal_v2/BEQAS-report.docx) · [原始数据与复现步骤](docs/formal_v2/README.md)

在 6 类任务、3 档预算和 10 个独立种子的有限采样测试中，新版调度器相对旧诊断版降低了平均归一化误差，但仍落后于固定短包和冻结基线。研究分支保留完整负结果，原工作台求解器未切换。

## 核心算法研究分支

从 `8648889` 冻结的工作台算法另开研究路径，保留原基线。当前完整策略没有在三比特 Ising 配对实验中表现出稳定优势。见[基线审计](docs/baseline_audit.md)、[算法设计](docs/research/design.md)、[实验报告与失败案例](docs/research/analysis.md)、[配置](configs/research.json)和[测试记录](docs/research/tests.txt)。

在仓库根目录使用 deqas。下面的命令用新求解器运行一次能量任务，结果文件夹必须尚不存在。

```powershell
conda activate deqas
python -m experiments.joint examples/pauli/task.json examples/pauli/resources.json results/research-pauli --optimizer adam
```

使用 `--optimizer spsa` 进行累计 SPSA 训练，`--method full` 使用在线策略，`--noise 0.005` 启用模拟信道。分布目标仅支持 SPSA 类优化。输出 run.json 保存候选参数、动作与计费日志，学习模式另存 online.pt。使用 `experiments.solve_task` 或工作台仍运行基线。

复现实验建议使用干净的分支副本。配对实验为防止覆盖已有记录，在新目录运行。要重新生成报告，先归档副本中 docs/research/paired，再把命令中的 results/paired-replay 改为 docs/research/paired。其余脚本默认更新 docs/research 下的相应产物。

```powershell
python -m pytest -q
python -m experiments.audit_baseline
python -m experiments.fixed_training
python -m experiments.variance
python -m experiments.paired_research results/paired-replay
python -m experiments.noise_sweep
python -m experiments.coverage
python -m experiments.research_report
```

## 统一量子线路工作台

在项目根目录激活 deqas，运行 `python -m experiments.studio`，访问 [本地工作台](http://127.0.0.1:8765/tasks)。

1. **题目分析**　输入问题或填入示例。点击「分析题目」，核对 Agent 的解释和标准化任务。
2. **资源限制**　确认模型，指定初态、预算（500–1,000,000 shots）、SPSA 步数（1–10）、深度（1–64，最多 256 个双比特门）、门集和硬件连接。点击「开始求解」。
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

对照/消融可通过 `--method B0|B1|B2|M1|M2|A1` 切换。每次运行在 `results/` 下保存：解析后的配置、逐事件日志、预算账本、冻结线路 QASM/JSON、有限 shots 与离线精确指标、收敛图和依赖版本。

批量公平对照：

```powershell
conda run -n deqas python -m experiments.batch --config configs/ising4.yaml --methods B0 B1 B2 M1 M2 A1 --seeds 0 1 2
conda run -n deqas python -m experiments.summarize --root results
```

## 已实现范围

- P0：变长线路编码、合法性/深度/CNOT 约束、DeepQuantum 有限 shots 后端、QWC 分组、组内协方差统计、统一幂等预算账本、缓存隔离与独立精确诊断。
- P1：固定 Ansatz VQE（B0）、随机结构搜索（B1）、锦标赛演化的均匀预算 B2、SPSA 与稳定 gate ID 参数继承；新增 PennyLane 风格 shot-adaptive（iCANS1）参数优化器，按参数梯度方差在真实预算内分配 shots。
- P2：不确定性感知追加测量（M1）、组间方差分配（M2）、关闭继承消融（A1）；旧 GA 支持局部重排、恒等门初始化与优化步继承；新增独立 `compiler.py`（DAG、零角/同轴/自逆化简、RZZ/SWAP 展开、耦合图最短路路由），尚未接入旧 GA 主搜索。
- 统一求解器：同一 `Objective` 接口支持 Hamiltonian、目标量子态和目标概率分布；M2 动态预算与 SPSA 参数优化直接集成在 `experiments.solve_task`，无需模型 Agent。
- 工作台：`python -m experiments.studio` 提供任务配置、线路/图可视化、冻结后独立诊断、预算账本、搜索曲线和运行历史。界面采用实验记录风格，支持悬浮提示、点击跳转、门/节点/事件/SPSA 详情、`?task=` 深链、记录过滤和复制；界面设计参考见 `skills/ui/`。
- P4/P6：新增 TensorCircuit 风格 DQAS（逐层结构 logits + REINFORCE）；DeepQuantum 密度矩阵噪声后端支持 depolarizing、振幅/相位阻尼和读出翻转，工作台默认仍为 ideal。
- 同预算基线：`experiments.baselines` 提供 fixed HEA、随机结构、局部演化、M2 与 DQAS 的统一预算对照，记录实际 shots、最终线路、离线归一化误差/保真度/TV、深度与双门数；首轮 6 比特 Heisenberg 预检见 [同预算基线协议](docs/baseline_protocol.md)。正式 10 种子矩阵和 ADAPT-VQE/supernet 基线尚未完成，不把 3 种子预检写成性能结论。
- 工程交付：统一 CLI、JSONL/CSV/QASM/图表输出、核心测试、配置与参考仓库审计；本轮以高星仓库（PennyLane、Qiskit、TensorCircuit、BQSKit、Optuna、TorchQuantum、DeepQuantum）为源码证据，低星仓库仅保留历史审计。

M3 自适应变异、H2 和真实硬件仍属于任务书中的可选扩展；本轮新增的噪声后端、编译器和 DQAS 是独立可测试机制，不等同于完整 M3 或已证明的性能收益。

## 设计边界

搜索包不会导入 `beqas.analysis.exact`。DeepQuantum 后端内部可以从状态向量构造有限 shots 随机样本，但只向上层返回计数，搜索器无法读取概率或精确期望值。最终确认在选择冻结后进行，禁用历史缓存，且确认结果不触发重新选择。

详细说明见 [设计文档](docs/design.md)、[V3 算法映射与实现状态](docs/algorithm_mapping.md)、[参考实现与源码审查](docs/reference_code_review.md)、[同预算基线协议](docs/baseline_protocol.md)、[参考仓库审计](docs/reference-audit.md) 与[双规模实际预检结果](docs/preflight-results.md)。

需要更有挑战性的测试题时，可使用 [6 比特海森堡链基准](examples/heisenberg6/README.md)：其精确基态能量为 **−9.974308535551685**，基态需要真实纠缠，无法用类似 MaxCut 样例的深度 1 乘积线路通过。配置见 `configs/heisenberg6.task.json` 与 `configs/heisenberg6.resources.json`。

## 同预算基线

`experiments.baselines` 在同一任务、种子、门集、拓扑、深度/双门限制和总 shots 下比较固定 HEA、随机结构、局部演化、当前 M2 与 DQAS；精确态矢只在最终线路冻结后作为离线指标。命令、指标定义、公平性限制和文献依据见 [同预算基线协议](docs/baseline_protocol.md)，首轮 6 比特预检表见 [baseline_pilot_heisenberg6](docs/baseline_pilot_heisenberg6/runs.csv)。

```powershell
python -m experiments.baselines configs/heisenberg6.task.json `
  configs/heisenberg6.resources.json results/baselines/heisenberg6-30k `
  --methods fixed_hea,random,evolution,m2,dqas `
  --seeds 0 1 2 --budget 30000 --batch 128 --hea-layers 2 --dqas-layers 4 --force
```

首轮 30,000 shots、3 种子只是接口与评测预检：M2 平均归一化误差 0.3958、平均深度 2.0，其他方法为 0.4548–0.7512；样本太少，不能据此宣称性能优势。正式结论需要 10 种子、多种任务/规模/预算、ADAPT-VQE 与 supernet 基线以及配对置信区间。

## 基础遗传算法修复

2026-12-23 对旧 B0/B1/B2/M1/M2/A1 路径做了一次定点修复：B2 默认使用 active population 的锦标赛父代选择（`parent_selection=uniform` 可复现旧随机行为）；结构变异后子代继承 SPSA 优化步数；新增旋转门从 0 角度开始；`move_gate` 真正执行局部重排；SPSA 事件额外记录差值/梯度标准误、梯度 SNR，并可用 `spsa_min_snr` 暂停低信噪比更新。

随后按高星参考仓库补充了独立机制：`beqas.quantum.noise.NoiseModel` 与 DeepQuantum density-matrix 后端、`beqas.optimization.ShotAdaptiveOptimizer`、`beqas.learning.dqas`、`beqas.circuits.compiler`。旧 GA 路径仍只支持 `Ry/Rz/CNOT`，编译器尚未接入主搜索；完整门集演化/DAG 接入、Optuna pruner、TorchQuantum shared supernet 与多种子性能对照尚未完成。当前 `pytest -q` 为 **103 passed**，源码证据和未完成项见 [参考实现与源码审查](docs/reference_code_review.md)。阶段一按指导书新增的自演化求解器见下文“阶段一自演化搜索”。

## 阶段一自演化搜索

`beqas.search.phase1` 提供一个有限预算的统一自演化循环：

- `src/beqas/circuits/operator_pool.py`：`RX/RY/RZ`、`RXX/RYY/RZZ`、`CX/CZ/SWAP` 门池，精确降阶、原生门资源统计、`legal_circuit` 与 QASM 输出；
- `src/beqas/circuits/structure.py`：训练、删除、替换、重连、移动和 donor 片段重组动作，父代快照/失败回退；
- `src/beqas/learning/encoders.py`：任务类型、比特/预算、硬件边密度、局部 X/Y/Z、边上 XX/YY/ZZ、混合/高阶 Pauli 项、线路历史与动作资源特征；
- `src/beqas/learning/structure_policy.py`：PyTorch 双层 MLP + masked softmax + REINFORCE，带保存/恢复；
- `src/beqas/learning/reward.py`：按实际 shots 归一化，结合父子 95% 置信度和深度/双门成本的奖励；
- `src/beqas/optimization/adaptive.py`：按累计训练步数调度的 `AdaptiveSPSA`，低 SNR 重试/跳过，`spsa_state` 按门 ID 继承；
- `src/beqas/search/phase1.py`：M0（固定 SPSA）、M1（仅自适应参数）、M2（随机合法结构动作）、M3（任务 Pauli 轴启发式）、M4（学习策略）；每轮父子等额训练、同 shots 比较、final reserve 独立确认。

命令与结果文件：

```powershell
python -m experiments.phase1 configs/heisenberg8-e1.task.json `
  configs/heisenberg8.resources.json results/phase1-formal/e1-1000k `
  --methods M0,M1,M2,M3,M4 --seeds 42,43,44,45,46 --budget 1000000 `
  --batch 128 --max-iterations 2000 --min-snr 0.5 --patience 0
```

每个运行输出 `best_circuit.qasm`、`parameters.json`、`energy_history.csv`、`gradient_history.csv`、`architecture_history.jsonl`、`policy_history.csv`、`budget_usage.json`、`validation_report.json`、`task.json`、`resources.json`、`result.json`，根目录输出 `baseline_comparison.csv/json`。8 比特 2×4 网格 Hamiltonian 的配置、精确谱、5 种子 × 1,000,000-shot 正式矩阵与限制见 [阶段一报告](docs/phase1_report.md) 与 [A–D 参考映射](docs/reference_mapping.md)。正式矩阵显示功能验收通过，但 M2–M4 未优于 M0 固定浅层 Ansatz，M1 因低 SNR 跳过/重试显著更差；不得宣称学习策略已有收益。逐种子原始表与汇总在 `docs/phase1_formal_heisenberg8/`。

