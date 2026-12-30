# BEQAS 设计说明

## 1. 可信边界

正式搜索的数据流为：`SearchPolicy -> Evaluator -> BudgetLedger -> DeepQuantumBackend`。任何测量必须先由账本预留，请求成功后按实际 counts 结算；结果未知的异常按预留上限保守结算。搜索阶段的上限是 `B - B_final`，最终确认只能使用 `B_final`。

DeepQuantum 后端内部构建线路并得到状态向量，再用传入的 NumPy 随机数生成器抽取有限 shots 样本。状态和概率不会从 `sample()` 返回。这样既使用了 DeepQuantum 的线路语义，也避免搜索层读取精确期望值。`beqas.analysis.exact` 只由最终选择冻结后的 `experiments.offline` 子进程导入。

## 2. 线路与继承

线路是有序 `GateSpec` 元组，支持 `Ry`、`Rz`、相邻双向 `CNOT`。每个门有稳定 ID。插入/删除保留其他门的 ID 与参数；替换门型或作用比特会生成新 ID 并小角度初始化。A1 仅将所有子代旋转参数重置，用于关闭参数继承。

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
| B2 | 单亲变异、精英/结构多样性、均匀 shots |
| M1 | B2 + 区间重叠时成对追加均匀 shots |
| M2 | M1 + 按组内 `sqrt(sample variance)` 分配新增 shots |
| A1 | 正式实验采用 M2 + 子代不继承旋转参数，早期预检采用 M1 |
| C1 | M2 + 从两条不同且 SPSA 精修过的候选线路取门序前缀/后缀交叉；父代不足或无合法子代时退回单亲变异 |

区间能保守区分时记录 conservative acceptance/elimination；预算不足或轮数到达而区间仍重叠时，事件明确写为 heuristic point ranking，不声称统计显著。初始化候选先通过固定初始 shots 建立首批种群；迭代期间新生成的非零参数子代在比较前会完成当前配置和预算允许的 SPSA 步，零参数线路明确记录为零步冻结候选。

## 5. 输出与复现

每次运行保存解析配置、软件版本、种子、事件 JSONL、可核对预算 CSV、QASM/线路 JSON、有限 shots 指标、离线精确误差和采样收敛图。`experiments.batch` 保留每个方法/种子的原始目录，`experiments.summarize` 只从这些原始指标生成 CSV 和图表。

UUID 仅作追踪键，不参与随机采样；所有算法随机性来自一个按 CLI seed 初始化的 NumPy Generator。相同环境、配置和 seed 下，线路结构、参数、shots、能量和选择可复现。

## 6. 交叉算子范围

C1 在 gate order 上切分，不做量子线路等价化或纠缠结构匹配。交叉后会验证门合法性、深度和 CNOT 上限，SPSA 重新优化子代参数，并让其通过与 M2 相同的 shots/不确定性比较。初始线路未做 SPSA 的候选不能直接当交叉父代；至少有两条不同结构且 SPSA 步数大于零的候选后才开始交叉。C1 是实验 CLI 的可选方法，不会改变网页 `/tasks` 的统一求解器。

## 7. 已知范围

本版验证 CPU 理想有限 shots 路径。M3 自适应变异、噪声模型、H2、真实硬件与 OpenFermion 化学流水线为可选扩展，未用理想模拟结果冒充实现。C1 的门序前缀/后缀交叉不保证改善能量，也不意味着父代达到数学局部极小值。

