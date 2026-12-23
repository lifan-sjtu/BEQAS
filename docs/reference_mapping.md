# 阶段一 A–D 与高星参考的映射

本文件只记录阶段一实际落地或明确保留为后续工作的机制。源码证据、commit、许可证和高星审计见 [参考实现与源码审查](reference_code_review.md)；`docs/reference-audit.md` 中的低星仓库仅是历史审计，不是本阶段的实现依据。

## 1. 高星参考 → 阶段一模块

| 阶段一要求 | 实际模块/接口 | 高星参考依据 | 当前边界 |
|---|---|---|---|
| A 持久参数、累计 SPSA | `src/beqas/optimization/adaptive.py::AdaptiveSPSA`；`Trial.spsa_state`、`Trial.child` | PennyLane v0.43.3 `pennylane/optimize/spsa.py` 的同时扰动与梯度标准误；PennyLane `shot_adaptive.py` 的运行均值/方差 shots 规则 | 不是 PennyLane 代码复制；`AdaptiveSPSA` 的 `a/c/alpha/gamma/offset` 与 SNR 重试是本项目的独立实现 |
| A 低 SNR 继续测量/暂停 | `AdaptiveSPSA.step` 的 `min_snr`、`max_retries`、`trial.gradients` | PennyLane SPSA 不确定度与 shot-adaptive 思路；项目旧 SPSA 修复记录 | 只对参数梯度做判断；不评估精确期望 |
| B 门池与高能门 | `src/beqas/circuits/operator_pool.py` | Qiskit 门集/CouplingMap 概念；BQSKit gate-set 与局部合成的门成本原则；DeepQuantum 4.5.0 原生 `rxx/ryy/rzz/cx/swap` | RXX/RYY/RZZ/SWAP 精确保真值分解；不宣称复现 BQSKit QSearch |
| B 结构动作与合法掩码 | `src/beqas/circuits/structure.py` | 指导书的结构增删/替换/重组要求；Qiskit DAG/耦合图的合法性约束 | `recombine` 仅从最多 8 个 donor 采样连续片段；不保证全局最优 |
| B 资源统计 | `operator_pool.count_resources`、`legal_circuit`、`keep_identity=True` | Qiskit 编译资源/耦合限制；BQSKit 门成本核算 | 零角模块在训练前即预留资源，避免训练后越界 |
| C 任务图编码 | `src/beqas/learning/encoders.py::pauli_axis_strengths/task_features` | 指导书 Hamiltonian 加权相互作用图；HamQASBench 的结构/Pauli 支持集思想（仅作评测审计） | 高阶项进入总权重与计数，不展开成多比特门级表示 |
| C 线路/动作编码 | `encoders.circuit_features/state_features/action_features` | Qiskit DAG/深度/双门成本；QAS 编码器的可解释特征思路 | 所有特征来自任务规格和搜索统计，不读取精确态矢 |
| D 结构策略 | `src/beqas/learning/structure_policy.py` | TensorCircuit DQAS 的结构概率/REINFORCE 思路；PennyLane 的优化器状态分离 | 使用 PyTorch 双层 MLP + masked softmax；不是 TensorCircuit 的逐层 DQAS 实现 |
| D 奖励与选择 | `src/beqas/learning/reward.py`、`src/beqas/search/phase1.py` | 有限 shots 统计误差、最终冻结/独立确认、QAS 评测中结构成本的思想 | 奖励仅依据父子同 shots 的采样损失、SE 和线路成本；没有精确能量项 |
| D 统一循环/M0–M4 | `src/beqas/search/phase1.py::run_phase1`；`experiments/phase1.py` | 指导书的有限预算闭环；Qiskit DAG 的候选合法性；TensorCircuit DQAS 的策略更新 | M4 没有跨任务预训练 checkpoint；本轮只跑单种子 pilot |
| 后端 | `src/beqas/backends/deepquantum_backend.py`、`src/beqas/quantum/noise.py` | DeepQuantum 4.5.0 密度矩阵通道、门实现；Qiskit Aer/NoiseModel 概念交叉参考 | 阶段一 pilot 使用 ideal 后端；噪声配置不混入搜索选择 |

## 2. M0–M4 的方法定位

| 方法 | 参数学习 | 结构动作 | 动作选择 | 用途 |
|---|---|---|---|---|
| M0 | `ParameterOptimizer("spsa")` | 无 | 无 | 固定 Ansatz + SPSA 基线 |
| M1 | `AdaptiveSPSA` | 无 | 无 | 仅验证持久参数与自适应 shots |
| M2 | `AdaptiveSPSA` | 增/删/替换/重连/移动/重组 | 均匀随机合法动作 | 功能保持的随机结构搜索 |
| M3 | `AdaptiveSPSA` | 同上 | Hamiltonian Pauli 轴/相互作用启发式 | 任务感知但不学习策略 |
| M4 | `AdaptiveSPSA` | 同上 | `StructurePolicy` masked softmax | 学习结构策略 |

## 3. 参考使用原则与未完成映射

- 高星仓库只作为算法原理和接口语义的参考；本仓库没有复制其源码，也没有新增 Qiskit/PennyLane/TensorCircuit/TorchQuantum 运行时依赖。
- DeepQuantum 是唯一主后端；对噪声、通道参数和密度矩阵的实际能力以 `docs/reference_code_review.md` 中记录的 4.5.0 验证为准。
- 尚未移植：Optuna successive-halving pruner 的独立调度、TorchQuantum shared supernet/参数共享、BQSKit QSearch 的全局搜索、Qiskit SABRE 的完整启发式路由、PennyLane QNG/AdaptiveOptimizer 的独立实现。
- 已完成：8 比特 E1/E2 的 1,000,000-shot、种子 42–46、M0–M4 正式矩阵（功能验收通过，研究上未显示 M2–M4 优于 M0，M1 显著更差）；结果见 [阶段一报告](phase1_report.md) 与 `docs/phase1_formal_heisenberg8/`。
- 尚未完成的阶段一实验：带纠缠固定 HEA、ADAPT-VQE、随机/演化、DQAS、supernet 的同预算对照；真实硬件与工作台噪声 UI。
