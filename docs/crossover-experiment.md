# C1：SPSA 精修候选之间的线路交叉

## 算法定义

`C1` 是以 `M2` 为基线的单一消融变体。初始化、Hamiltonian、SPSA 设置、shots 账本、区间重叠时的方差感知追加测量、精英保留和最终独立确认都沿用 `M2`。

区别在产生新候选的步骤：当种群里至少有两条结构不同且做过 SPSA 的候选时，随机选两条，将父代 A 的门序前缀与父代 B 的门序后缀拼成子代；若门 ID 冲突则重新分配 ID。子代先检查线路深度、CNOT 数和门合法性，再由现有 SPSA 和有限 shots 流程重新优化、评价。早期没有两条合格父代，或连续尝试都得不到合法混合结构时，退回 M2 的单亲变异。

这里的“局部最优候选”是做过当前配置指定步数 SPSA 的候选，不是已经证明达到数学局部极小值的线路。父代中保留下来的参数块可能在子代环境中失效，所以交叉结果可能更好、相同或更差。

## 配对实验

主指标是冻结后由离线精确诊断计算的 `energy_error = E(circuit) - E_ground`，越小越好。采样搜索能量用于在线决策，噪声更大，不用它单独判优。每个方法使用相同的 Hamiltonian、预算、门集、深度/CNOT 上限、SPSA 参数、硬件后端和随机种子；方法执行顺序固定为 `M2`、`C1`，通过同 seed 配对减少随机初始化差异。

PowerShell 命令（建议先做 4 比特、20 个配对 seed 的试验）：

```powershell
conda run -n deqas python -m experiments.batch --config configs/ising4.yaml --methods M2 C1 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --output-root results/crossover-ising4
conda run -n deqas python -m experiments.summarize --root results/crossover-ising4
conda run -n deqas python -m experiments.compare_methods --root results/crossover-ising4 --baseline M2 --candidate C1
```

随后在独立目录重复六比特任务：

```powershell
conda run -n deqas python -m experiments.batch --config configs/ising6.yaml --methods M2 C1 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --output-root results/crossover-ising6
conda run -n deqas python -m experiments.summarize --root results/crossover-ising6
conda run -n deqas python -m experiments.compare_methods --root results/crossover-ising6 --baseline M2 --candidate C1
```

`batch` 为每种方法和 seed 保存独立结果目录，包含解析配置、环境版本、事件、shots 账本、最终线路和离线精确误差。`compare_methods` 会验证同配置下的 seed 是否完整配对，并输出逐 seed 差值 `paired_differences.csv` 与汇总 `paired_comparison.csv`。均值差定义为 `C1 - M2`，负值表示 C1 的该指标较低；对能量误差，负值代表更好的能量精度。Bootstrap 区间用于描述配对均值的不确定性，不应单独当作算法优势证明。

每次重复实验请换一个新的 `--output-root`，因为单次运行会拒绝覆盖已存在的结果目录。两个方法必须在同一批运行中完成，避免误把不同配置或种子集合配成一组。

## 如何判断优劣

先看 `energy_error` 的配对均值和中位数，再看每个 seed 的正负差、bootstrap 区间和误差箱线图。只有均值变好但大多数 seed 变差，说明收益可能被少数运行拉动；少数 seed 变好但深度/CNOT 明显增加，则需报告精度与线路资源的代价。再检查 `shots_spent`、`search_seconds`、`depth`、`cnot_count`、`parameter_count` 和 `candidates_evaluated`，并从 `events.jsonl` 查看交叉比例、回退比例、保守淘汰和区间重叠次数。

最终结论至少应报告：任务规模、总 shots 预算、配对 seed 数、两方法能量误差均值/中位数、配对差的方向和区间、线路资源差异、失败运行数及软件/提交版本。先用少量 seed 检查完整链路，再扩到 20 个或更多配对 seed；不要只挑表现最好的 seed。
