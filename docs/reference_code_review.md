# 参考实现与源码审查记录

审查日期：2026-12-23。基线提交：`418a3cf`。本轮目标是修复基础遗传算法（旧 `B0/B1/B2/M1/M2/A1` 路径）并补充可回查的源码审查，不把未运行过的外部代码标成已复现。

## 1. 审查范围与方法

- 直接读取本地源码并核对调用链，而不是只看 README。
- 修改前后运行 `pytest -q`；修改后运行 `compileall` 和同预算 smoke。
- 外部参考仓库分为两类：
  1. 已经在 `docs/reference-audit.md` 中登记 commit/许可证和用途的仓库；
  2. V3 指导书第 12A 节新增列出、但本轮没有在隔离环境克隆和逐文件阅读的仓库。第二类明确标记为**待核实**。
- 本轮没有从外部仓库复制代码；没有引入新依赖。

## 2. 本地核心源码审查

| 文件/符号 | 输入、输出与机制 | 本轮发现 | 处理与验证 |
|---|---|---|---|
| `src/beqas/quantum/spsa.py` `optimize_spsa` | 输入 `Candidate`、`Evaluator`、rng、步数、shots；输出优化后候选与 `SPSAStep` 列表。同时扰动所有旋转参数，以两个方向的 energy 差估计梯度。 | 原实现只保存 `gradient_norm`，没有差值/梯度标准误；结构变异后 `Candidate.child` 不继承优化步数，学习率调度每次都从 `offset+1` 开始。 | 增加 `difference_se`、`gradient_se`、`gradient_snr`、`accepted`；加入可选 `min_snr` 暂停机制；`Candidate.child` 继承步数。`tests/test_spsa.py`、`tests/test_evolution.py` 通过。 |
| `src/beqas/evolution/operators.py` `_apply_mutation`、`mutate` | 输入父代、操作类型和 rng；输出合法子代。原有操作包括插入/删除/替换/插入 CNOT/删除 CNOT/移动门。 | B2 的父代选择在 runner 中均匀随机；`move_gate` 看似存在但没有移动；新旋转使用 `N(0, 0.1)`；门集/拓扑约束部分硬编码。 | 增加真实重排、0 角初始化、`space` 传递、锦标赛父代选择函数；`tests/test_evolution.py` 新增 4 项断言。 |
| `src/beqas/search/runner.py` `run_search` | 输入配置、后端、objective、rng；按 B0/B1/B2/M1/M2/A1 组织初始化、评价、选择、局部 SPSA 和最终确认。 | B2 在 active population 上均匀随机选父代，进化压力没有进入选择环；事件未记录父代选择方式。 | B1 仍为随机单亲；B2 默认 tournament（无放回抽样后按 sampled energy 取优，`uniform` 可回退）；事件添加 `parent_selection`、`parent_tournament_size`、`parent_pool_size`。`tests/test_runner.py` 通过。 |
| `src/beqas/circuits/genome.py` `Genome`、`GateSpec`、`Candidate` | `GateSpec` 保存类型/比特/参数/稳定 ID；`Candidate` 保存线路结构、参数、能量、父代和元数据。 | `Candidate.child` 丢弃累计优化步数，导致参数优化调度在每次结构变化后重置。 | 增加 `inherit_optimization_steps`，默认继承；A1 显式不继承。 |
| `src/beqas/circuits/builder.py` `build_circuit` | 将 `GateSpec` 元组转成 DeepQuantum 线路；在测量基下追加基变换门。 | 支持范围仍只有 `ry/rz/cnot`；没有 RX、RZZ 或编译/化简。 | 保持原范围；在文档中标注，不宣称已支持完整门集。 |
| `src/beqas/optimization/__init__.py` `Trial`、`ParameterOptimizer` | `Trial` 持久保存 ID、moments、steps、损失/梯度历史；优化器支持 SPSA、parameter-shift + Adam。每次测量通过 `Meter` 计费。 | 研究路径已较完整；没有统一的训练提前停止和不确性驱动追加 shots。 | 未改动；确认研究路径的参数继承与预算计费逻辑。 |
| `src/beqas/trainability/__init__.py` `probe`、`classify` | 用重复参数平移估计某参数梯度、标准误和 SNR；归类为 `resolved/noisy/stalled/converged`。 | 只有局部探针，没有 `barren` 类别、深度/宽度大样本扫描，也没有自动跨策略调度。 | 记录为 P3 部分完成，不把局部 SNR 当作指数级 scaling 证据。 |
| `src/beqas/learning/scheduler.py` `Scheduler` | 四臂 contextual ridge bandit：`explore/train/probe/refine`；接收状态特征和合法动作，输出动作和概率。 | 没有 MLP/REINFORCE，也没有完整 policy checkpoint 和统一日志 schema。 | 记录为 P4 部分完成。 |
| `src/beqas/budget/ledger.py`、`src/beqas/search/meter.py` | 预留/提交/失败保守结算；最终确认与搜索预算隔离；`Meter` 按实际 counts 计费。 | 本轮 smoke 与实际测试未见超支；最终确认仍使用剩余预算。 | `tests/test_budget.py`、`tests/test_runner.py`、`tests/test_reproducibility.py` 通过。 |
| `src/beqas/backends/deepquantum_backend.py` | 只允许 `noise_id="ideal"`；从 DeepQuantum 状态向量抽样后只返回 counts。 | 工作台/主后端没有物理噪声；精确态矢不返回给搜索层。 | 保持隔离；不把研究噪声入口当作工作台能力。 |
| `experiments/joint.py`、`experiments/pooled.py` | 研究路径的候选/策略/调度与噪声入口；`joint` 的合法动作包括 add/drop/replace/rewire/train。 | 没有 `move` 动作；不能与旧 `Genome` 路径混称同一表示；完整策略结果已有负结果，不能宣称稳定优势。 | 未改动，避免破坏已有实验语义；下一阶段再统一动作集。 |
| `experiments/studio.py`、`experiments/solve_task.py` | 工作台和统一目标求解器；`studio` 构造 old-search space 和 `/api/history`；`solve_task` 支持 Hamiltonian/态/分布。 | 工作台仍是旧求解器的可视化，不是 V3 research/pooled 的完整控制器。 | 保留；文档说明边界。 |

## 3. B2 遗传算法问题的根因与修复证据

### 3.1 根因

1. **选择压力缺失**：runner 对 B2 从 `records` 中均匀抽取单个父代；再对子代做精英/结构去重。均匀抽样使得大量评价预算被低质量父代消耗，进化压力主要来自末端的精英截断，而不是父代选择。
2. **参数调度重置**：`Candidate.child` 构造新候选时没有复制 `optimization_steps`；SPSA 调度从第 1 步重新开始，并且新门参数从 `N(0, 0.1)` 开始。结构变化后既失去训练进度，又引入随机非恒等初始扰动。
3. **移动算子名不副实**：`move_gate` 没有重排线路，导致演化动作统计中“局部重排”实际上没有作用；这会让操作消融和动作分布分析失真。
4. **不确定度信息缺失**：SPSA 只记录 `gradient_norm`，无法判断一次扰动差分是否高于测量噪声；这会诱导“有梯度更新”的假象。

### 3.2 修复后的行为

- B2 默认 `parent_selection="tournament"`、`parent_tournament_size=2`，从 active records 中抽候选并按 **sampled energy** 取最小。`parent_selection="uniform"` 仍可做旧行为消融。B1 保持独立随机父代，B0 保持固定 ansatz。
- `Candidate.child` 默认复制父代 `optimization_steps`；A1 重置参数时同时归零。
- 新插入/替换的旋转门参数为 `0.0`；`move_gate` 真正改变序列顺序并保留 ID/参数。
- `optimize_spsa` 记录 `difference_se`、`gradient_se`、`gradient_snr`、`accepted`；`spsa_min_snr` 可以要求低于阈值的步骤不更新并暂停。默认关闭以保持旧配置可复现。
- 测试：`tests/test_evolution.py` 验证重排、恒等初始化、训练步继承、锦标赛父代偏好低采样能量；`tests/test_runner.py` 验证 B2 使用 active population 选父代并记录事件；`tests/test_spsa.py` 验证不确定度与暂停。

### 3.3 尚未验证的结论

- 本轮没有做多种子、多预算的 B2 vs B1 性能显著性检验；只做了 smoke，不得据此声称 B2 更好。
- 旧 GA 路径仍只支持 `Ry/Rz/CNOT`；没有实现 RZZ、DAG、化简和完整 compiler 成本。
- `experiments/pooled.py` 已有更完整的候选池/策略调度实验，但未与本轮旧 GA 路径做同预算公平对照。

## 4. 外部参考仓库

### 4.1 已有登记（来源：`docs/reference-audit.md`，2026-12-16）

既有审计只记录仓库级 commit、许可证和用途，没有记录每个仓库的真实源码文件/类/函数和最小复现；本轮未重新克隆或执行这些仓库，因此下列条目只能作为**已有登记**，不能视为本轮逐文件源码审查完成。

| 仓库 | 登记 commit | 许可证（登记值） | 本项目用途/状态 |
|---|---|---|---|
| [TuringQ/deepquantum](https://github.com/TuringQ/deepquantum) | `6bf27003994332c5634a69dbc0d360fa9464b444` | Apache-2.0 | 主线路/测量后端；已使用 |
| [cesar-hernando/Genetic-Algorithm-Quantum-Circuits](https://github.com/cesar-hernando/Genetic-Algorithm-Quantum-Circuits) | `4de9ce552c9bcda0f39839d8109a59bf27a3df12` | 元数据未声明 | 门序列/变异思路；本轮 B2 修复参考方向，未复制代码 |
| [measurement-reduction-adapt-vqe](https://github.com/azhar-ikhtiarudin/measurement-reduction-adapt-vqe) | `16e5eaa2bafa5808737ef0af01964712dd848605` | Apache-2.0 | 测量分配概念 |
| [Quantum_architecture_search](https://github.com/yuxuan-du/Quantum_architecture_search) | `429be34bd7ccce60453344a3e72f05fba07dde1e` | NOASSERTION | 搜索空间与实验设计 |
| [RL-Quantum-Measurement-Optimization](https://github.com/Linghua-Zhu/RL-Quantum-Measurement-Optimization) | `1cd0061f38d0f055c670aa607941dc3f688f31c8` | MIT | 动态 shots 分配概念 |
| [EVOVAQ](https://github.com/Quasar-UniNA/EVOVAQ) | `0932bd79b8959a3ec71f2c7ba51694332997eb44` | MIT | 演化 VQA 结构参考 |
| [Evolving_Quantum_Circuits](https://github.com/tandeitnik/Evolving_Quantum_Circuits) | `c54e4bf05ff82ecafbbf00270397ddb98a55b492` | MIT | 线路演化表示参考 |
| [torchquantum](https://github.com/mit-han-lab/torchquantum) | `8dc3255c51477dd4c28892049571df032c77e2ff` | MIT | PyTorch 模拟接口对照 |
| [quantum-incremental-execution](https://github.com/GBisi/quantum-incremental-execution) | `e0368ef683c566ca9d1eace0878fa9d72dedf319` | AGPL-3.0 | 只借鉴增量执行概念，不复制代码 |
| [Quantum-Optimization-using-Evolutionary-Algorithms](https://github.com/sarwarisak/Quantum-Optimization-using-Evolutionary-Algorithms) | `ac74dbcce5920401d0fbea1c5a3141a5bd54d41d` | 元数据未声明 | 演化实验参考 |
| [awesome-QAS](https://github.com/Aqasch/awesome-QAS) | `359d08c38362fba5d70b4eef9673b4bac6fa1ecf` | 元数据未声明 | QAS 文献索引 |
| [OpenFermion](https://github.com/quantumlib/OpenFermion) | `3da8ac07e06052b8f946afb816d89e3cf49e2353` | Apache-2.0 | 未来 H2 扩展，首版不依赖 |

### 4.2 指导书 12A 新增/强调、本轮待核实的参考方向

本轮没有在源码目录外新建隔离 clone；以下仓库的真实源码路径、类/函数、输入输出、公式、资源和最小复现均**待核实**。这里只列出指导书要求核对的地方，不能当作已经阅读或移植。

| 方向 | 待核实入口 | BEQAS 现有对应模块 | 本轮状态 |
|---|---|---|---|
| TorchQuantum | 量子模拟、参数化线路、梯度接口 | `src/beqas/backends`、`quantum/spsa.py` | 已有旧登记；本轮未重新读源码 |
| PennyLane / demos | `gradients/parameter_shift`、自动微分与有限 shots | `optimization/__init__.py` | 未在隔离环境 clone；参数平移 + Adam 为本地实现，未做外部交叉验证 |
| TensorCircuit(-ng) | DQAS/`op_pool`、结构 logits、双层更新 | `learning/scheduler.py`、`search/` | 未 clone/阅读；当前只有 bandit，不声称 DQAS 复现 |
| Qiskit / Qiskit Aer | DAG、耦合图、SabreSwap、NoiseModel | `circuits/`、`quantum/noise`、`budget/ledger.py` | 未 clone/阅读；当前没有 DAG/路由/编译 pass |
| BQSKit | 线路综合、结构变换、门集约束 | `circuits/`、`evolution/operators.py` | 未 clone/阅读；当前没有 compiler/synthesis pass |
| Optuna | 搜索空间、pruner、多保真调度 | `experiments/pooled.py`、`search/scheduler.py` | 未 clone/阅读；当前调度是本地实现 |
| Du QAS / TensorRL-QAS / RankedQAS / QAS-Bench / SQuASH / TD-QAS | 结构/参数双层、策略、排名、基准、代理、拓扑分阶段 | `learning/`、`search/`、`experiments/` | 未 clone/阅读；除既有审计中的 Quantum_architecture_search 外均待核实 |

### 4.3 许可证与代码复用结论

- 已有记录中存在 `NOASSERTION`、未声明许可证和 AGPL-3.0 仓库；在人工核对许可证之前，不复制这些仓库的源码。
- 本轮所有修改均为本地独立实现，没有新增第三方依赖或外部源码文件。
- 外部仓库逐文件审查（commit、许可证、真实源码路径、类/函数、输入输出、公式、资源假设、可移植机制、最小验证）是本轮未完成的交付项；不能用本文件中的“待核实”表格替代该工作。

## 5. 验证记录

- 修改前：`pytest -q` = **60 passed**。
- 修改后：`pytest -q` = **67 passed in 14.22s**（冷启动一次为 18.90s）。
- `python -m compileall -q src experiments tests`：通过。
- 同预算 4 比特 smoke：B1/B2/M2 的 spent、search、confirmed、candidate 数与父代选择事件见 `docs/algorithm_mapping.md`。
- 工作台/浏览器回归不在本轮范围；本轮修改不改变 `experiments/studio.py` 与前端资源。

## 6. 下一步审查清单

1. 在隔离目录浅克隆 4.2 表中的仓库，记录 HEAD、许可证、实际文件/函数和最小示例，再补充到本文件。
2. 对 PennyLane parameter-shift、Optuna pruner、Qiskit noise/DAG 做可运行的最小交叉验证。
3. 为 B2 选择策略做多种子、多预算的同预算对照和统计检验；在此之前不报告优势。
4. 将 `move`/合法动作掩码与 `experiments/joint.py`、`experiments/pooled.py` 统一，或明确保留两套表示并分别测试。
5. 补 P3/P4/P6 的验收实验和文档，再更新 `docs/formal_v3` 之外的正式报告。
