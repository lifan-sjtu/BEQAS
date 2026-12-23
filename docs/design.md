# BEQAS 设计说明

## 1. 可信边界

正式搜索的数据流为：`SearchPolicy -> Evaluator -> BudgetLedger -> DeepQuantumBackend`。任何测量必须先由账本预留，请求成功后按实际 counts 结算；结果未知的异常按预留上限保守结算。搜索阶段的上限是 `B - B_final`，最终确认只能使用 `B_final`。

DeepQuantum 后端内部构建线路并得到状态向量，再用传入的 NumPy 随机数生成器抽取有限 shots 样本。状态和概率不会从 `sample()` 返回。这样既使用了 DeepQuantum 的线路语义，也避免搜索层读取精确期望值。`beqas.analysis.exact` 只由最终选择冻结后的 `experiments.offline` 子进程导入。

## 2. 线路与继承

线路是有序 `GateSpec` 元组，支持 `Ry`、`Rz`、相邻双向 `CNOT`。每个门有稳定 ID。插入/删除或局部重排保留其他门的 ID 与参数；替换门型或作用比特会生成新 ID，新旋转从 0 角度（恒等门）开始。子代继承父代的累计优化步数，使 SPSA 学习率调度不因结构编辑而重置。A1 仅将所有子代旋转参数重置并将优化步数归零，用于关闭参数继承。

深度由各 wire 的最早可执行层计算，而不是简单门数。每次变异后检查 qubit 范围、相邻拓扑、深度与 CNOT 上限。结构哈希不含参数/ID；参数哈希包含门 ID、结构和 IEEE 浮点序列化值。

## 3. 测量与统计

Pauli 项以 q0 到 q(n-1) 的字符串表示。首版使用贪心 QWC 分组；X 基追加 H，Y 基追加 S†（以 `Rz(-pi/2)` 等价实现）再追加 H。组的每个 shot 先计算

`Y_g = sum(h_k * p_k)`，

然后累计 `sum_y` 和 `sum_y2`。因此样本方差天然包含组内协方差，不会错误地把同组 Pauli 项当作独立观测。恒等项只加到能量偏置，不消耗 shots。

每个固定参数评价流在创建时获得不可变序号 j。Hoeffding 半径严格使用任务书的 `delta_j` 与 `delta_{j,g,s}` 分配；追加样本只更新同一流。参数变化会创建新流。最终确认强制创建无缓存的新流。

## 4. 算法对应

| 方法 | 本实现 |
|---|---|
| B0 | 固定硬件高效 Ansatz，有限 shots SPSA |
| B1 | 每轮独立随机结构，相同 SPSA/评价器 |
| B2 | 单亲变异、锦标赛选择（默认 `tournament`，可配 `uniform` 复现旧行为）、精英/结构多样性、均匀 shots |
| M1 | B2 + 区间重叠时成对追加均匀 shots |
| M2 | M1 + 按组内 `sqrt(sample variance)` 分配新增 shots |
| A1 | 正式实验采用 M2 + 子代不继承旋转参数，早期预检采用 M1 |

区间能保守区分时记录 conservative acceptance/elimination；预算不足或轮数到达而区间仍重叠时，事件明确写为 heuristic point ranking，不声称统计显著。所有进入比较的候选都先完成配置的局部 SPSA 步；零参数线路会明确记录为零步冻结候选。每一步 SPSA 在事件和记录中同时报告扰动差值标准误、梯度分量标准误和 `gradient_snr`；`gradient_norm` 只是带噪估计，不能当作真实梯度范数。配置 `spsa_min_snr`（默认 0，即关闭）后，低于阈值的步不会更新参数并暂停后续步。

## 5. 输出与复现

每次运行保存解析配置、软件版本、种子、事件 JSONL、可核对预算 CSV、QASM/线路 JSON、有限 shots 指标、离线精确误差和采样收敛图。`experiments.batch` 保留每个方法/种子的原始目录，`experiments.summarize` 只从这些原始指标生成 CSV 和图表。

UUID 仅作追踪键，不参与随机采样；所有算法随机性来自一个按 CLI seed 初始化的 NumPy Generator。相同环境、配置和 seed 下，线路结构、参数、shots、能量和选择可复现。

## 6. 已知范围

本版验证 CPU 理想有限 shots 路径。M3 自适应变异、交叉、噪声模型、H2、真实硬件与 OpenFermion 化学流水线为可选扩展，未用理想模拟结果冒充实现。

