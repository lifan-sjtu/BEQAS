# 参考实现与源码审查记录

审查日期：2026-12-23。代码基线：`862641b`（`research/trainable-beqas`），基线之后新增了噪声后端、shot-adaptive 优化、DQAS 策略、DAG/编译/路由以及同预算基线套件。本轮只复用公开算法的思想，不复制外部仓库源码，也不引入 Qiskit、PennyLane、TensorCircuit、BQSKit、Optuna 的运行时依赖；主模拟器仍是 DeepQuantum 4.5.0。

## 1. 审查范围与方法

- 先按指导书第 12A 节列出候选仓库，再在仓库外 `D:\code study\Three\dq\BEQAS-references\` 浅克隆或直接读取唯一主依赖的安装源码。
- 记录 commit、许可证、真实文件/类/函数、公式与资源假设；只有当前仓库能实现、能计费、能测试的部分才标为“已落地”。
- 低星或研究型仓库只保留审计记录。`TD-QAS`、`awesome-QAS`、`EVOVAQ` 等复制 GitHub 时发生 `Failed to connect to github.com:443`/`RPC failed; curl 28`，不声称读过其源码。
- 精确态矢和精确概率不进入搜索层；所有线路评价都经过 `Meter`/`BudgetLedger`，使用有限 shots。

## 2. 高星参考仓库源码审查

以下星标数为 2026-12-23 通过 GitHub API 查询的值；许可证以本地 LICENSE 文本或仓库元数据为准。第三列为本地参考目录（`BEQAS-references`）中的路径。

| 仓库 | commit | 许可证 / 星标 | 关键源码 | 本项目用途 |
|---|---|---|---|---|
| [Qiskit](https://github.com/Qiskit/qiskit) | `af92376c49ce3718d842007e6cd3b516d83ec76e` | Apache-2.0 / 8071 | `qiskit/transpiler/passes/routing/sabre_swap.py:33,111-132`；`qiskit/transpiler/coupling.py` | DAG/依赖、耦合图距离、最短路 SWAP 路由、map 恢复 |
| [PennyLane](https://github.com/PennyLaneAI/pennylane) | `14a45fb15a9d7594a0010c3e8ebd444375e4cb92`（v0.43.3） | Apache-2.0 / 3567 | `pennylane/optimize/shot_adaptive.py:188,405,440-455`；`spsa.py:21` | iCANS1 风格按参数 shot 分配、参数平移梯度方差 |
| [TensorCircuit](https://github.com/tencent-quantum-lab/tensorcircuit) | `b6bbca7f2fd3bfda4e4471665274b22e646aef26` | Apache-2.0（本地 LICENSE 文本；API 返回 NOASSERTION）/ 362 | `tensorcircuit/applications/dqas.py:87-103,191,380-415` | DQAS 逐层结构概率、REINFORCE、参数/结构交替思想 |
| [TorchQuantum](https://github.com/mit-han-lab/torchquantum) | `8dc3255c51477dd4c28892049571df032c77e2ff` | MIT / 1690 | `torchquantum/algorithm/quantumnas/super_layers.py:83,138,162,194`；`super_utils.py:32,188` | 共享参数 supernet 与 `ArchSampler` 的 `plain/limit_diff/progressive` 采样策略对照 |
| [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) | `cb25c0586c2fdbaf62a402d2b7d166b776f4d145` | Apache-2.0 / 728 | 本地克隆的噪声/后端目录（本轮只登记，未作为实现依赖） | 物理噪声设计的交叉参考；实际通道使用 DeepQuantum |
| [BQSKit](https://github.com/BQSKit/bqskit) | `9324d64a65f147ecffec005a122eb5a491a3fefc` | BSD-style（本地 LICENSE；API 返回 NOASSERTION）/ 188 | `bqskit/passes/synthesis/qsearch.py:29,43,44,180,210` | GateSet、局部化简、RZZ/SWAP 展开与综合成本的分层思路 |
| [Optuna](https://github.com/optuna/optuna) | `9fa7c90e431008144a828c90b4e09c5a347df06e` | MIT / 15267 | `optuna/pruners/_successive_halving.py:15,167,185,252-269` | successive-halving 的 rung 晋升/早停语义对照；尚未移植为独立 pruner |
| [DeepQuantum](https://github.com/TuringQ/deepquantum) | PyPI `4.5.0`（实际安装） | Apache-2.0 / 173 | `site-packages/deepquantum/channel.py:16,49,58,91,100,141,215,255,266,306`；`circuit.py:1558,1576,1585` | 唯一主后端；密度矩阵噪声通道、`ry/rz/cnot`、状态/采样 |
| [PennyLane Demos](https://github.com/PennyLaneAI/demos) | `2662aa0ebf754dc9718f3c105902b09b7d92586c` | Apache-2.0 / 682 | 方法背景（barren plateau、shot adaptive、VQE） | 指标与同预算对照的方法参考，不直接复制代码 |

### 2.1 已落地的机制

- **PennyLane shot-adaptive**：`src/beqas/optimization/__init__.py` 的 `ShotAdaptiveOptimizer` 用参数平移得到每个参数的梯度和方差，维护梯度运行平均 `chi` 与方差 `xi`，以 iCANS1 公式决定下一轮每参数 shots，并在 `Meter` 的搜索预算内拟合。当前实现只适用于可微 Hamiltonian/state 目标；distribution 的非线性 TV 明确要求 SPSA。所有参数平移评价按真实 shots 计费。
- **TensorCircuit DQAS**：`src/beqas/learning/dqas.py` 的 `DQASPolicy`/`run_dqas` 使用逐层 softmax 结构分布、采样 architecture、用 `(baseline-loss)` 的 REINFORCE 更新结构 logits；`ParameterOptimizer` 可在每个采样结构内做 SPSA 参数训练。它与现有 `Bandit` 和 `Scheduler` 并列，不替换旧主流程。
- **Qiskit DAG/coupling**：`src/beqas/circuits/compiler.py` 实现依赖 DAG、零角删除、同轴合并、自逆消除、`RZZ -> CX RZ CX`、`SWAP -> 三个 CX`、基于耦合图最短路插入 SWAP，并在结束时恢复逻辑到物理映射。当前路由是“最短路 + SWAP”的教学型实现，**不是**完整的 SABRE 前层/扩展集/衰减启发式；文档和类名不把它冒充 SABRE。
- **BQSKit 综合原则**：Compiler 使用局部 gate-set 简化、严格门集检查和可核查的深度/双门计数；A* `QSearch` 和 Hilbert-Schmidt residual 未移植。
- **DeepQuantum 噪声**：`src/beqas/quantum/noise.py` 定义 `NoiseModel`，`DeepQuantumBackend` 在 `noise_id != ideal` 时使用 `QubitCircuit(..., den_mat=True)`，在每个门后对相关 qubit 施加 DeepQuantum 的 `depolarizing/amp_damp/phase_damp` 通道，并实现可选的读出头翻转。DeepQuantum 的通道参数是 `sin(theta)^2`，因此 `channel_angle(p)=asin(sqrt(p))`。搜索层仍只收到 counts。
- **Optuna/TorchQuantum 对照**：当前 `experiments/pooled.py` 的 cohort/多保真逻辑是项目已有实现；本轮记录 successive-halving 的排序晋升语义和 `ArchSampler` 的采样策略，但尚未加入独立 pruner 或 shared supernet。不能把这两项写成已接入主流程。

## 3. 本地代码审查摘要

| 文件/符号 | 机制 | 本轮处理 |
|---|---|---|
| `src/beqas/evolution/operators.py`、`src/beqas/search/runner.py` | B2 父代选择、变异、SPSA 跨代步数 | 已修复：锦标赛选择、真实 `move_gate`、零角初始化、`Candidate.child` 继承 `optimization_steps`、SPSA 记录标准误/SNR 与低 SNR 暂停。详见 `docs/algorithm_mapping.md`。 |
| `src/beqas/circuits/genome.py`、`builder.py` | 工作台线路表示 | 仍是 `Ry/Rz/CNOT` 的有限表示；`compiler.py` 支持更多 gate tuple，但尚未并入 `Genome`/Builder 主搜索。 |
| `src/beqas/quantum/spsa.py` | 旧 B 系列 SPSA 与学习率 | 共享 `spsa_learning_rates`/`spsa_update`；新增差值/梯度标准误、SNR 和 `min_snr`。 |
| `src/beqas/search/meter.py`、`budget/ledger.py` | 统一计费与最终预留 | 搜索只拿 counts；新优化器/策略全部通过 `Meter` 计费；最终确认独立预留。 |
| `src/beqas/backends/deepquantum_backend.py` | 有限 shots 与噪声 | 已增加 density-matrix 噪声路径；理想路径保持 state-vector；只返回 counts。 |
| `src/beqas/optimization/__init__.py` | Trial/参数优化 | 新增 `ShotAdaptiveOptimizer`；`Trial.shot_adaptive` 按稳定 ID 持久化。 |
| `src/beqas/learning/dqas.py` | 结构策略 | 新增 DQAS REINFORCE 适配器；尚未进入 `joint.py`/`pooled.py` 的默认方法列表。 |
| `src/beqas/circuits/compiler.py` | DAG/化简/路由 | 新增；尚未改变旧 `Genome` 搜索空间。 |
| `experiments/baselines.py`、`tests/test_baselines.py` | 统一评测 | 新增固定 HEA、随机结构、局部演化、M2、DQAS 的同预算 runner、离线指标和汇总；3 种子 Heisenberg 预检写入 `docs/baseline_pilot_heisenberg6/`。 |

## 4. 低星/历史参考的定位

`docs/reference-audit.md` 是 2026-12-16 的历史登记，包含 0 星研究仓库、许可证未声明仓库和 AGPL-3.0 仓库。它们仅保留为设计比较和工作记录，不是当前实现的依赖，也没有复制其源码。当前实现的主要算法依据均来自上表的高星仓库和实际主依赖 DeepQuantum；低星仓库的许可证/代码风险不进入构建链。

## 5. 验证记录

- 本轮修改前：`pytest -q` = **67 passed**。
- 本轮新增测试：`tests/test_noise.py`、`tests/test_compiler.py`、`tests/test_shot_adaptive.py`、`tests/test_dqas.py`、`tests/test_baselines.py`、`tests/test_operator_pool.py`、`tests/test_phase1.py`。
- 当前全量：`pytest -q` = **101 passed in 31.96s**（2026-12-23；阶段一新增测试后）。
- `python -m compileall -q src experiments tests`：通过。
- 噪声：手动验证 `amp_damp=1`、`depolarizing=0.2`、`readout=1`；测试覆盖 ideal/noisy 区分、`NoiseModel` 解析和统计结果。
- 编译：测试覆盖 DAG 层级、零角/同轴/自逆化简、RZZ/SWAP 展开、非相邻 CNOT 路由、映射恢复、有向边拒绝，以及用 DeepQuantum 状态比较的等价性。
- shot-adaptive：测试覆盖实际计费、Trial 状态继承、final reserve 不动、distribution 拒绝和预算不足返回失败。
- DQAS：测试覆盖手算 REINFORCE 更新、结构参数、合法操作池、实际 shots 与最终冻结；手动 2-qubit GHZ 实验曾用 5000 shots（final 500）找到 `h0,cx01`。
- 同预算基线：`tests/test_baselines.py` 验证固定 HEA 合法性与可复现性、五种方法的预算/约束/指标范围、DQAS 重复性及汇总；6 比特 Heisenberg、30,000 shots、3 种子预检的原始表在 `docs/baseline_pilot_heisenberg6/`，协议见 `docs/baseline_protocol.md`。
- 这些是新机制的正确性/计费验证，不是 B2/策略性能排名；没有做 10 种子统计。

## 6. 未完成与下一步

1. 把 `compiler.py` 的 DAG/门集接入 `Genome`/Builder 搜索，而不是只作为独立优化器；同步处理 RZZ 的门集声明和成本。
2. 把 DQAS 与 `joint.py`/`pooled.py` 的调度和候选池对齐，并扩展现有 3 种子预检为 10 种子、多任务/多预算的正式对照；在此之前不声称优于 bandit/SPSA 基线。固定 HEA、随机结构、局部演化、M2 与 DQAS 的统一 runner 已加入 `experiments.baselines`，其首轮结果只作为预检。
3. 将 Optuna 的 successive-halving rung 晋升语义与现有 cohort race 做独立实现/对照；TorchQuantum 的 shared supernet 暂未移植，需先确定参数共享约束。
4. 工作台默认仍是旧求解器/理想后端；如要让噪声可配置，需要在任务资源/CLI 中显式暴露并保持最终确认独立计费。
5. 按 `指导书.md` 的阶段一重构另见 [阶段一报告](phase1_report.md) 与 [阶段一参考映射](reference_mapping.md)：新增 operator pool、功能保持结构演化、任务编码、masked REINFORCE 策略、持久 SPSA 状态和同预算 M0–M4 学习搜索；旧的 DQAS、编译器、噪声和 shot-adaptive 模块仍保留，未删除。
6. P3 的 barren plateau 大样本扫描、H2/LiH、10 比特压力测试和真实硬件仍未完成。
