# 统一求解器与复现记录

工作台与 experiments.solve_task 共享 src/beqas/search/unified.py。旧版基态曲线在 /legacy，/archive 和 /legacy-states 仅供兼容旧实验。新样例放在 examples 下，seed 均为 42。

| 任务 | 总预算 | 实耗 | 独立确认 | 理想诊断 |
|---|---:|---:|---|---|
| 六节点最大割 | 30000 | 29976 | 3000 次割值均为 7 | 枚举最优 7 |
| −XX − ZZ | 3000 | 2988 | 期望值 −2 | Bell 态为基态 |
| Bell Φ+ | 3000 | 2988 | 投影命中率 1 | 保真度 1 |
| 00、11 等概率 | 3000 | 2988 | 1 − TV 为 0.98 | 1 − TV 为 1 |

首轮仅用单门变异的最大割试验停在割值 6。加入 22% 概率的随机乘积态重启后，同种子得到 011001，深度 1，三个 Ry 门。调试使用了同一个测试实例。这是功能验收，不支持算法优势结论。Bell 线路是启发式初始候选之一。单个种子复测全命中不代表真实概率必为 1。

## 目标约定

保留 v1 对角图任务，按已提供边表核对 Hamiltonian。v2 顶层只有 version、n_qubits 和 objective。2–8 比特，q0 最左。直接查看 configs 中的 *.task.json。

- hamiltonian 指定 min 或 max、常数和实系数 Pauli 串。恒等项写入 offset。QWC 分组，组内先按 shot 求加权和再估计方差。
- state 接受 zero、plus、ghz、w、比特串、空格分隔的复振幅。模拟对目标态的二元投影，理想保真度仅在冻结后报告。不含投影硬件电路。
- distribution 接受计算基顺序的非负权重并归一化，最大化 1 − TV，即频率与目标在各分量的较小值之和。有限样本得分有偏，不能据此认定达到精确分布。

## 统一接口与独立求解器

搜索层入口是 `beqas.search.search(objective, cfg, starts, mutate)`。它只依赖 `beqas.search.objective.Objective` 协议：`groups`、`bound`、`sample`、`summarize` 和 `radius`。`experiments.objectives.SampledObjective` 把 hamiltonian、state、distribution 三类任务适配到同一协议；新增目标不需要修改搜索循环。`experiments.solve_task` 直接调用该入口，不经过旧版演化求解器。

M2 动态预算分配与 SPSA 参数优化都在独立求解器内。SPSA 的正负扰动、学习率和参数更新复用 `beqas.quantum.spsa` 的共享函数，与旧 runner 使用同一公式；事件会记录 `spsa_step`、`spsa_role`、`spsa_gain`、`spsa_perturbation` 和 `gradient_norm`。M2 只在复评阶段按组内样本标准差分配新增 shots，每组至少 2 shots，并保留初筛、扰动和复评共用的幂等账本。

## 算法

将目标统一转换为最大化得分。搜索层只读取采样统计。保留前八名，在前四名中抽父代，变异继承保留门的参数。SPSA 每步正负扰动各组 32 shots，按得分差上升。无旋转角时跳过。初筛、扰动和复评共用账本；最终 10% 独立复测。事件里的 score 是内部最大化分数，min 任务的 confirmed 已还原符号。

Hamiltonian 的 `ideal`、`optimum` 与 `distance` 只在冻结后由精确对角化计算；state 的保真度、distribution 的精确全变差同样只在冻结后诊断报告。搜索循环不导入 `beqas.analysis.exact`。

区间重叠时优先复评半径较大者，每轮竞争最多两批。组间以组内标准差分配，每组至少 2 shots。单组时只有候选间分配。固定参数流按编号和样本量分摊错误概率；分布任务用所有基态子集上的 Hoeffding 并合界。界宽时仍按点估计排序。尾部预算只复评现有领先者。SPSA 信号不代表梯度可训练性证明。

## 工作台与测试

工作台由 `python -m experiments.studio` 启动，页面在 `/tasks`。静态资源独立放在 `experiments/web/`，包含任务配置、冻结线路、结果摘要、搜索收敛、预算账本、独立确认、直方图、分组统计和运行历史。界面采用纸白/墨黑/锈红的实验记录风格，减少卡片与圆角；悬停指标、线路、图节点、事件和预算条可看摘要，点击指标/预算行/目录可跳转，点击线路门、图节点、SPSA 行和事件行可打开详情，键盘可操作。支持 `?task=` 深链、记录过滤、复制 QASM/比特串、展开全部记录和移动端布局。`/api/history` 从 `results/` 读取记录；`POST /tasks` 只接受同源 JSON 并调用独立求解器。演示记录可用 `examples/make_examples.py` 重建。

```powershell
python -m pytest -q
python -m experiments.studio
```

`tests/test_unified.py` 覆盖三类目标的统一协议、M2 非均匀分配、SPSA 事件与共享调度公式；`tests/test_studio.py` 覆盖工作台静态资源、历史读取、模型校验的 Origin/Content-Type 检查与错误路径。当前提交时 31 项测试通过。界面设计参考保存在 `skills/ui/`，来源与固定提交见 `skills/README.md`。
