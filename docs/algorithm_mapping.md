# V3 指导书机制映射与实现状态

审查日期：2026-12-23。代码基线提交：`862641b`（`research/trainable-beqas`）。本轮包含基础遗传算法修复和一批高星参考仓库驱动的机制补充；没有重跑 `formal_v2`，已有 `formal_v3` 报告和原始结果保持不变。未提交的新模块见 `docs/reference_code_review.md`。

状态含义：**已有** = 代码与测试可核查；**本轮修复** = 本轮补上缺口并通过回归；**部分** = 已有骨架但未达到指导书完整验收；**未实现** = 当前分支没有对应实现。

## P0 基线与可信边界

| 指导书要求 | 当前实现 | 状态 | 证据 |
|---|---|---|---|
| 线路表示、合法性、深度、双比特门上限 | `src/beqas/circuits/genome.py`、`builder.py`、`validation.py`；门为 `Ry/Rz/相邻双向 CNOT` | 已有，范围有限 | `tests/test_evolution.py`、`tests/test_fixed.py` |
| 有限 shots 后端 | `src/beqas/backends/deepquantum_backend.py` 使用 DeepQuantum 仿真后抽样，只返回 counts | 已有 | `tests/test_backend.py`、`tests/test_information_isolation.py` |
| QWC 分组与组内协方差 | `src/beqas/quantum/pauli.py`、`statistics.py`、`evaluator.py` | 已有 | 统计与工作台测试 |
| 幂等预算账本、最终确认隔离 | `src/beqas/budget/ledger.py`、`search/runner.py`；最终确认只使用 `budget - spent` | 已有 | `tests/test_budget.py`、`tests/test_runner.py` |
| 精确诊断仅在冻结后可用 | `beqas.analysis.exact` 只被离线诊断路径导入；搜索包不导入精确求解器 | 已有 | `tests/test_information_isolation.py` |
| 配置、种子、原始结果和复现 | `src/beqas/search/config.py`、`experiments/run.py`、`experiments/batch.py`；结果目录含配置、事件、账本、QASM 和依赖版本 | 已有 | `results/` 与 `docs/formal_v3/README.md` |
| 当前实际 shots 可核对、不得超支 | 事件记录本组和累计 shots，账本检查 `spent + total <= budget` | 已有 | 本轮 smoke 与预算测试 |

未完成：10 比特压力扫描、完整噪声模型和硬件执行不在本轮验证范围内。

## P1 连续参数优化

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 稳定参数标识与参数绑定 | `GateSpec.gate_id`、`Candidate.theta`、`Trial.ids` | 已有 | 研究路径使用 `Trial`，基础搜索使用 `Candidate` |
| 保留优化器状态、步数和历史 | `Trial.moments/steps/losses/gradients/training` | 已有 | 研究路径 |
| 结构编辑后参数和训练步数连续 | `Candidate.child` 默认继承 `optimization_steps` | **本轮修复** | 之前每次变异后 SPSA 学习率从第 1 步重新开始 |
| 新参数接近恒等 | `insert_rotation` / `replace_gate` 新旋转使用 `0.0` | **本轮修复** | 原先 `rng.normal(0, 0.1)` 不是恒等 |
| 删除门后清理参数和状态 | `Candidate.theta` 由基因组重建；`Trial.child` 过滤失效 ID 的 moments | 已有 | `tests/test_training.py` |
| 局部变化只重置受影响参数 | 新增/替换旋转门参数为 0；未变门保留参数；A1 可整体重置 | 部分 | 尚无按门分组的部分重置策略 |
| SPSA 持久调度 | `spsa_learning_rates`、`optimize_spsa` 使用累计 `optimization_steps` | **本轮修复** | 继承修复后跨代连续 |
| 可选参数平移 + Adam | `ParameterOptimizer(method="adam")` 使用参数平移梯度和 Adam | 已有 | 研究路径；分布目标只允许 SPSA |
| 按参数 shot 自适应（iCANS1） | `src/beqas/optimization/__init__.py` 的 `ShotAdaptiveOptimizer`：参数平移梯度/方差、运行平均 `chi/xi`、按公式分配下一轮 shots；`Trial.shot_adaptive` 持久保存 | **本轮新增** | 参考 PennyLane `shot_adaptive.py`；只允许 Hamiltonian/state，distribution 拒绝；全部通过 `Meter` 计费 |
| 多保真训练预算 | `Meter`/`ParameterOptimizer` 按实际线路调用计费；`pooled.py` 有分段候选预算 | 部分 | 尚无统一 early-stop；新 shot-adaptive 按参数调整 shots，但不替代多保真调度 |
| 梯度不确定度 | `SPSAStep`/事件新增 `difference_se`、`gradient_se`、`gradient_snr`、`accepted` | **本轮修复** | `gradient_norm` 仍保留，但不再冒充真实梯度范数 |
| 低信噪比暂停 | `spsa_min_snr` 配置；低于阈值时不更新并停止后续步 | **本轮修复** | 默认 0 保持旧行为 |
| 分布式目标上的微分 | 只允许 SPSA 类方案，不用 TV 导数冒充可微 | 已有 | `ParameterOptimizer` 显式拒绝 distribution + Adam |

## P2 线路表示与稳定演化

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 变长顺序线路 | `GateSpec` 元组，允许插入、删除、替换 | 已有 | 非 DAG |
| 稳定门 ID | 插入/删除保留已有 ID；替换/新门生成新 ID | 已有 | `tests/test_evolution.py` |
| 插入旋转门 | `insert_rotation` | 已有 | |
| 删除门 | `delete_gate`、`delete_cnot` | 已有 | |
| 替换门型 | `replace_gate`、`insert_cnot` | 已有 | |
| 局部重排 | `move_gate` 真正移动门并保留 ID/参数 | **本轮修复** | 原实现实际上是空操作 |
| 纠缠门 | 相邻双向 CNOT；参数化 RZZ 编译 | 部分 | CNOT 已有；`compiler.py` 可把 RZZ 展开为 CX-RZ-CX，但 Genome/Builder 尚未声明 RZZ |
| 化简/编译 | `src/beqas/circuits/compiler.py`：依赖 DAG、零角删除、同轴合并、自逆消除、RZZ/SWAP 展开、耦合图最短路 SWAP 路由与 mapping 恢复 | **本轮新增，部分** | 旧 Genome/Builder 搜索尚未使用该编译器；路由是教学型最短路，不是完整 SABRE 启发式 |
| 合法动作掩码 | `restrict`、`mutate` 先约束后验证；研究路径 `joint.proposals` 构造合法动作 | 已有，部分 | `restrict` 只对 CNOT 拓扑和 Rz 做简化约束；未覆盖完整门集 |
| 精英保留与多样性 | `select_diverse` + 结构哈希去重；B2 父代锦标赛选择 | **本轮修复** | 见下方 B2 修复 |
| 父代/动作/参数血缘追溯 | `Candidate.parent`、`Candidate.metadata`；事件记录 parent id | 已有，部分 | 尚无统一的从子代回滚到父代的操作日志 |
| 理想态/含噪成本分离 | 理想态仅离线分析；搜索使用 sampled objective；`DeepQuantumBackend` 现支持 density-matrix 噪声 | **本轮增强** | 工作台默认仍为 ideal；新 `NoiseModel` 支持 depolarizing/amp_damp/phase_damp/readout |

## P3 可训练性在线诊断

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 反复探针、梯度方差、SNR | `src/beqas/trainability/__init__.py` 的 `probe` 使用重复参数平移测量 | 已有，部分 | 只选择单个参数，最多 3 轮；未做在线持续监测和趋势外推 |
| 正常/停滞/噪声/贫瘠平台 | `classify` 返回 `resolved/noisy/stalled/converged` | 部分 | 没有 `barren` 类别；停滞依赖外部计数 |
| 参数平移与 SPSA 交叉校验 | `probe` 用参数平移；SPSA 自身记录 SNR | 部分 | 未把两者系统性对照或自动切换 |
| 大规模深度/宽度扫描与置信区间 | 当前测试分支未见完整扫描；结果需查 research/formal 目录 | 未完成 | 不能从现有有限样本推断指数级结论 |
| 缓解或停止策略 | 低 SNR SPSA 暂停；训练调度可依据探针原因 | 部分 | 尚无统一自动恢复/追加 shots 策略 |

已有代码明确声明：局部统计警告不是指数级 scaling 的证据；不要据单个 SNR 宣称 barren plateau。

## P4 结构策略学习

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 上下文 bandit | `src/beqas/learning/scheduler.py` 的 `Scheduler`，四臂 `explore/train/probe/refine` | 已有，部分 | 每臂要求完整计费动作包；`export` 只有数组 |
| MLP/REINFORCE 策略 | `src/beqas/learning/dqas.py` 的 `DQASPolicy`/`run_dqas`：逐层 softmax 结构 logits + REINFORCE + 可选内层 SPSA；另有原 `Bandit` MLP | **本轮新增，部分** | 参考 TensorCircuit DQAS；尚未并入 `joint.py`/`pooled.py` 默认方法，也不同于完整 MLP contextual policy |
| 状态特征与动作掩码 | `joint.py` 构造 `proposals` 合法动作；`Scheduler.choose` 接收 features/legal | 部分 | 特征由调用处提供，未统一训练/推理 schema |
| 转移、动作和奖励日志 | `experiments/pooled.py`/`joint.py` 保存事件和候选记录 | 部分 | 没有 `policy_history.csv` 的统一定义 |
| 基线比较 | 已有随机结构与经典策略对照 | 部分 | 需运行同预算统计检验才能报告优势 |
| checkpoint 持久化 | `Scheduler.export` 可导出精度/奖励；完整 checkpoint 管理缺失 | 部分 | 未实现跨进程恢复协议 |

## P5 测量预算编码与调度

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 真实测量成本编码 | 按 group × shots 计费；账本和 evaluator 共用 | 已有 | |
| 预留/提交/失败保守结算 | `BudgetLedger.reserve/commit`；未知异常按预留上限结算 | 已有 | `tests/test_budget.py` |
| 最终确认独立预留 | 搜索只花 `B - B_final`，冻结后使用余量 | 已有 | `tests/test_reproduction.py` 与 runner |
| 候选早停/多保真 | `experiments/pooled.py` 有升/降级与分阶段评估 | 已有，部分 | 旧 GA `runner.py` 仍是单轮预算 |
| successive-halving 风格 rung | `src/beqas/search/meter.py`、`experiments/pooled.py` 的 cohort/阶段预算；Optuna 的排序晋升语义尚未独立移植 | 部分 | 参考 Optuna `_successive_halving.py`；当前仅保留已有 cohort race，未声称采用 Optuna 实现 |
| 区间与置信排序 | Hoeffding 区间、保守接受/淘汰；预算不足时标 heuristic ranking | 已有 | 用户可见事件说明 |
| M1/M2 动态分配 | M1 重叠追加；M2 按组内方差不均等追加 | 已有 | 旧引擎和统一求解器均保留 |

## P6 噪声

| 指导书要求 | 当前实现 | 状态 | 说明 |
|---|---|---|---|
| 有限 shots 与物理噪声分开报告 | 理想/噪声由 `DeepQuantumBackend(noise_id=...)` 显式区分；`NoiseModel.is_ideal` | **本轮新增** | 仍只向搜索层返回 counts；工作台默认 ideal |
| 退极化、振幅/相位阻尼、读出噪声 | `src/beqas/quantum/noise.py` + `DeepQuantumBackend` 的 density-matrix 路径 | **本轮新增** | 使用 DeepQuantum `den_mat=True` 通道；已测试 depol/amp_damp/readout；未做真实硬件标定 |
| 禁止在线使用精确态矢作为免计量信息 | 搜索只接收 counts/估计；精确模块仅在冻结后 | 已有 | `tests/test_information_isolation.py` |
| 同预算含噪/无噪对照 | 目前有后端/模型测试和研究入口，未做多种子完整扫描 | 部分 | 不能声称噪声下性能优势 |

## 高星参考仓库的落地对照

- **PennyLane**（v0.43.3，`14a45fb...`）：`pennylane/optimize/shot_adaptive.py` 的 iCANS1 运行均值/方差 shots 更新，落到 `ShotAdaptiveOptimizer`；`spsa.py` 的同时扰动—梯度的标准误思想，与旧的 `SPSA` 不确定度记录相互印证。
- **TensorCircuit**（`b6bbca7...`）：`applications/dqas.py` 的逐层结构概率、`preset_byprob` 采样、REINFORCE 更新，落到 `DQASPolicy`/`run_dqas`；它用 `Meter` 和消费有限 shots，不读取精确态矢。
- **Qiskit**（`af92376...`）：`DAGCircuit`/`CouplingMap` 的依赖与距离概念，落到 `compiler.py` 的 `build_dag` 和 `route`；当前路由只做最短路 SWAP，不是完整 SABRE。
- **BQSKit**（`9324d64...`）：局部 gate-set 化简、RZZ/SWAP 展开和 gate 成本统计；QSearch A* 未移植。
- **Optuna**（`9fa7c9...`）：successive-halving 的候选排序/rung 晋升语义已核对，尚未作为独立 pruner 接入；现有 cohort 调度保持原样。
- **TorchQuantum**（`8dc3255...`）：shared supernet/`ArchSampler` 已核对；当前 `Bandit` 和 `DQASPolicy` 不是 supernet，不宣称复现 QuantumNAS。
- **DeepQuantum**（PyPI 4.5.0）：唯一模拟后端；`NoiseModel` 通过 `QubitCircuit(..., den_mat=True)` 与 DeepQuantum 通道实现噪声，通道参数按 `sin(theta)^2` 转换。
- **Qiskit Aer**：已登记但未作为实现依赖；噪声实验使用 DeepQuantum 自身通道。

## 本轮修复的基础遗传算法缺陷

1. **B2 父代选择没有使用适应度**：原先从全部候选均匀随机选择，等价于随机重启。现在在 active population 上按 sampled energy 做无放回锦标赛选择（默认 2），`uniform` 配置可复现旧行为。
2. **结构变异后优化步数丢失**：`Candidate.child` 现在默认继承 `optimization_steps`，使 SPSA 调度跨代连续；A1 重置参数时归零。
3. **新旋转参数不是恒等门**：`insert_rotation`/`replace_gate` 使用 `0.0`，不再从 `N(0, 0.1)` 随机起步。
4. **`move_gate` 是空操作**：现在真正将门从源位置移动到目标位置，保持门 ID 和参数，并重新做合法性检查。
5. **变异门集被硬编码**：新门仍为 `ry/rz/相邻 cnot`，但 `mutate` 现在尊重传入的 `space` 门集和 CNOT 边限制；未声称支持 RZZ/X 门演化。
6. **SPSA 只有梯度范数**：现在同时记录差值标准误、梯度分量标准误、梯度 SNR 和是否接受；可选 `spsa_min_snr` 防止噪声方向随机游走。

当前 Genome/Builder 仍只支持 `Ry/Rz/CNOT`；`experiments/joint.py` 和 `experiments/pooled.py` 另有完整门集路径，但两者都没有并入 `move_gate`。这是指导书 P2 中尚未完成的部分，不应把本轮修复误称为完整 DAG/编译器重构。

## 验证与可复现结果

- GA 修复前基线：`pytest -q` 为 **60 passed**；GA 修复后曾为 **67 passed**。
- 当前全量：`pytest -q` 为 **103 passed in 40.00s**（2026-12-23；阶段一新增测试后）。
- `python -m compileall -q src experiments tests`：通过。
- 新测试覆盖：真实重排、恒等门初始化、优化步数继承、锦标赛父代、SPSA 不确定度记录、低 SNR 暂停；噪声模型/解析，DAG/化简/RZZ/SWAP/路由等价性，shot-adaptive 计费与分布目标拒绝，DQAS REINFORCE/合法操作池/final reserve；同预算基线的固定 HEA 合法性、可复现性、账户/指标范围与汇总。
- 同预算 4 比特 smoke（`configs/ising4.yaml`，seed 0，结果在 gitignored `results/ga-audit/`）：
  - B1：spent 9960，search −3.9375，confirmed −3.72，52 candidates，termination `insufficient_budget_for_complete_candidate`，父代 `random`。
  - B2：spent 9832，search −4.4375，confirmed −3.68，52 candidates，父代 `tournament`，历史优化步数出现 0 至 5。
  - M2：spent 9896，search −3.2864，confirmed −3.196，27 candidates，父代 `tournament`。
  - 这些只是链路与语义 smoke，不是性能排名，也不足以证明 B2 优于其他方法。

## 同预算基线套件

- 实现：`experiments/baselines.py`（`fixed_hea`、`random`、`evolution`、`m2`、`dqas`）；测试：`tests/test_baselines.py`。所有方法接受同一任务/种子/总 shots 和相同最终 10% 预留，离线精确指标只在冻结后计算。
- 协议与文献：`docs/baseline_protocol.md`；其中记录 QAS-Bench、BenchRL-QAS、HamQASBench、ADAPT-VQE、DQAS、QuantumNAS 等对评测设计的启示。
- 首轮 6 比特 Heisenberg 30,000-shot、3 种子预检：M2 平均归一化误差 0.39576、深度 2.0、双门 0.33；fixed_hea 0.48346/11.0/10.0，random 0.61999，evolution 0.45482，dqas 0.75116。原始表见 `docs/baseline_pilot_heisenberg6/`。
- 这 3 个种子只是接口与预算链路预检，不能宣称性能优势；M2 实际花 29,976 shots（分组下限留下余量），其他方法为 30,000，所有结果均由记录实际 `spent`。

## 阶段一自演化搜索

- 实现：`src/beqas/search/phase1.py`（M0–M4 统一循环）、`src/beqas/circuits/operator_pool.py`、`src/beqas/circuits/structure.py`、`src/beqas/learning/encoders.py`、`src/beqas/learning/structure_policy.py`、`src/beqas/learning/reward.py`、`src/beqas/optimization/adaptive.py`；CLI 为 `experiments/phase1.py`。
- M0 固定 Ansatz + SPSA；M1 仅 `AdaptiveSPSA`；M2 随机合法结构动作；M3 使用 Hamiltonian 局部/边 Pauli 轴启发式；M4 使用 masked REINFORCE 策略。`train` 是独立动作；父子比较前做等额局部训练；final 10% 由 `Meter` 独立预留。
- 任务编码含局部 X/Y/Z、边上 XX/YY/ZZ、混合/高阶 Pauli 项和硬件边密度；动作编码含相同轴信息。结构动作支持增删/替换/重连/移动/重组，`keep_identity=True` 为训练前的零角 RXX/RYY/RZZ 预留资源，防止训练后越界。
- 8 比特 Heisenberg E1/E2 配置在 `configs/heisenberg8-*`；已完成 5 种子 × 1,000,000-shot 正式矩阵。结果不支持 M2–M4 的收益：E1 归一化误差均值 M0 0.2014、M1 0.3855、M2 0.3025、M3 0.2203、M4 0.2823；E2 为 0.1954/0.2878/0.2396/0.2130/0.1962。M1 显著更差，M2–M4 相对 M0 的配对 95% 区间包含 0；详见 [阶段一报告](phase1_report.md)、[A–D 参考映射](reference_mapping.md) 和 `docs/phase1_formal_heisenberg8/`。

## 尚未完成的指导书内容

- P1：阶段一已实现累计 `AdaptiveSPSA`、SNR 重试/跳过和 patience；仍缺多保真训练预算的统一 early-stop，以及参数平移/SPSA 的自动切换框架（当前由算法选择手动指定）。
- P2：阶段一已实现高能门池、结构动作和资源预留；仍缺把 `compiler.py` 接入 Genome/Builder 主搜索、完整 RZZ/X 门演化与 `move` 进入 research/pooled 路径。
- P3：正常/停滞/噪声/贫瘠平台的大样本深度/宽度扫描、统计置信区间与自动缓解策略。
- P4：阶段一已实现 `StructurePolicy`/masked REINFORCE/策略保存；仍缺 DQAS 与 `joint.py`/`pooled.py` 的统一方法/日志 schema 和完整 checkpoint 调度。
- P5：旧 GA 的多保真/早停；Optuna successive-halving 独立 pruner 的接入。
- P6：工作台露出噪声配置、真实硬件标定与多种子含噪/无噪同预算对照；Aer 仅作为交叉参考。
- 外部参考：低星研究仓库 clone 失败或未验证，不能作为实现依据；高星仓库证据见 `docs/reference_code_review.md`。
- 任务覆盖：MaxCut、Ising、Bell/分布目标和 6 比特 Heisenberg 基准已有；QAS-Bench 任务、H2/LiH、10 比特压力测试以及 10 种子正式基线矩阵仍未完成。

## 复现

```bash
python -m pytest -q
python -m compileall -q src experiments tests
python -m experiments.run --config configs/ising4.yaml --method B2 --seed 0 --output results/ga-audit/b2-s0
```
