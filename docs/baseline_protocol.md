# 同预算基线协议与首轮预检

这份文档回答一个必须先于性能宣称的问题：**怎样判断 BEQAS 的自演化求解器确实有用？** 当前项目已经有 B0/B1/B2/M1/M2/A1 等内部方法与 `formal_v3` 的配对记录，但缺少公开算法视角下的同预算基线、预注册指标和失败率报告。本轮先补最小可复现的基线套件，再据此扩展正式矩阵。

## 1. 文献依据

| 文献 | 与本项目的关系 | 可借鉴的评测约束 |
|---|---|---|
| [QAS-Bench: Rethinking Quantum Architecture Search and A Benchmark](https://proceedings.mlr.press/v202/lu23f.html)，Lu et al., ICML 2023 | 将 QAS 算法放在统一的随机线路/随机幺正综合任务上比较，减少人工任务先验 | 固定任务与门集；同时报告电路再生和酉近似；不能只在少数手工例子上报最好一次 |
| [BenchRL-QAS: Benchmarking reinforcement learning algorithms for quantum architecture search](https://arxiv.org/abs/2507.12189)，Ikhtiarudin et al., 2025 | 9 种 RL/QAS 方法、2–8 比特、VQE/态对角化/VQC/态制备，含噪声设置 | 多算法、多任务、多规模；同时报告精度、深度、双门数、训练开销和失败率；无单一算法全胜是正常结果 |
| [Energy Accuracy Is Not Enough: A Structure-Aware Benchmark and Evaluation Protocol for QAS](https://arxiv.org/abs/2607.04845)，Niu et al. | 分子 Hamiltonian 任务上的结构敏感评测；指出仅看能量会掩盖无纠缠、电子数泄漏等问题 | 除能量外还要报告纠缠、态保真度、物理对称性/扇区泄漏和线路规模；不能以“达到化学精度”替代结构合理性 |
| [Benchmarking adaptive variational quantum eigensolvers](https://arxiv.org/abs/2011.01279)，Claudino et al., Front. Chem. 2020 | 比较 VQE 与 ADAPT-VQE，说明自适应算子生长与优化方法的差异 | 把 “固定 Ansatz + 参数优化” 与 “结构自适应 + 参数优化” 分开；报告线路规模与梯度测量成本 |
| [Differentiable Quantum Architecture Search](https://arxiv.org/abs/2010.08561)，Zhang et al., Quantum Sci. Technol. 2022 | DQAS 的逐层结构分布与参数/结构交替更新 | 结构策略要学习分布，而不是只做随机变异；结构更新同样消耗量子预算 |
| [QuantumNAS](https://arxiv.org/abs/2107.10845)，Wang et al., HPCA 2022 | 共享参数 supernet 与噪声感知架构搜索 | 共享参数会改变搜索与最终训练的预算解释，必须单独报告训练/微调成本 |
| [Variational Quantum Algorithms](https://arxiv.org/abs/2012.09265)，Cerezo et al., Nat. Rev. Phys. 2021 | VQA 的 barren plateau、shot noise、表达能力与可训练性背景 | 同时记录梯度信噪比、测量标准误、线路深度与双门成本 |

以上只用于确定评测问题和方法类别，不复制外部代码；实际后端仍是 DeepQuantum 4.5.0。

## 2. 我们认为“有用”需要同时满足什么

单看一次运行的能量低于某个数字不够。正式对照应逐项回答：

1. **精度**：在相同任务、初态、总 shots、门集合、拓扑、最大深度和最大双门数下，是否降低归一化误差或提高目标态保真度/目标分布 overlap？
2. **资源**：达到同一误差阈值所需的总 shots、最终线路深度和双门数是否更少？
3. **可靠性**：在 10 个预注册种子上是否稳定；报告均值、中位数、四分位、95% bootstrap 置信区间和失败率，不能挑选最好运行。
4. **可训练性**：参数平移/SPSA 探针的梯度信噪比、测量标准误和训练后期的停滞情况是否改善，而不只是线路表达能力变强。
5. **结构质量**：线路是否产生真实纠缠、是否在资源约束内、是否避免无意义的冗余门和物理扇区泄漏。
6. **可复现性**：每个方法使用相同输入、同一随机流约定、同一最终 10% 预留；原始记录、预算账本、环境与 git commit 可回查。

当前阶段**不能**宣称以上任一条已经成立。`formal_v3` 的结果甚至显示：双学习版平均归一化误差为 0.45487，冻结原版 0.36474，统一条件下的随机结构固定短包为 0.42511；结构学习和预算学习都没有显示可靠的独立收益。这说明必须先修评测基础设施，再谈算法优势。

## 3. 当前基线套件

实现：`experiments/baselines.py`。测试：`tests/test_baselines.py`。所有方法共用任务、资源配置、种子和总 shots；精确态矢只在方法冻结最终线路后计算离线指标，不进入搜索。

| 方法 | 定位 | 说明 |
|---|---|---|
| `fixed_hea` | 固定 Ansatz 强基线 | 合法的 `Ry/Rz + CX`（或允许的等价旋转/纠缠门）硬件高效 Ansatz；固定深度预算内自动降层；SPSA 训练，初始化由显式种子参数确定 |
| `random` | 随机结构搜索 | 与 `fixed_hea` 同一个 HEA 起点，使用 `experiments.joint` 的随机结构动作；不是“随机生成后不训练” |
| `evolution` | 局部演化搜索 | 同一 HEA 起点，`experiments.joint` 的随机候选锦标赛；不是完整群体遗传算法，避免把它夸大成 QAS-Bench 的演化基线 |
| `m2` | 当前工作台主求解器 | `beqas.search.unified.search`，M2 预算分配 + 持续 SPSA + 独立最终确认 |
| `dqas` | 学到的结构分布 | `beqas.learning.dqas.run_dqas`，逐层 softmax 与 REINFORCE；每个采样结构可做内层 SPSA |

公平性约定：

- M2 与 DQAS 使用自己的搜索空间；固定/随机/演化共享同一个 HEA 起点，这是为了把“是不是搜索结构”与“参数优化方法不同”部分分离，但仍不是所有变量都严格控制。
- joint 系方法使用 `batch=128`，M2 使用其内部 32 shots/组的分组策略；总预算相同但分组批大小不同，正式报告应把这一点列为限制。后续可加相同 batch/分组策略的消融。
- M2 因每组最小分配可能出现少量未花完余量；例如预检中 M2 花 29,976 / 30,000。脚本按实际 `spent` 记录，不允许超支，也不把余量伪装成已使用。
- 最终 10% 由 `Meter`/`BudgetLedger` 固定预留，评分使用独立最终确认；搜索阶段不能读取精确态矢。
- 所有运行保存 `runs.csv`、`summary.csv`、`summary.json`、`runs.json` 和逐次 `runs/*.json`，内含环境、配置哈希、种子、预算、实际消耗、最终线路和离线指标。

## 4. 指标

- Hamiltonian / diagonal Ising：`normalized_energy_error=(E-E_opt)/(E_max-E_min)`（最小化方向；最大化时反向），同时报告 `energy`、`optimum`、`energy_gap`、`energy_span`。
- 目标态：`infidelity=1-fidelity`，并保留 `fidelity`。
- 目标分布：`tv_distance=1-sum(min(p,target))`，并保留 `overlap`。
- 采样不确定性：`se`（Hamiltonian 由组内样本方差合并；态按有限 shots 二项方差；分布使用 Hoeffding 半径），不能与精确误差混淆。
- 结构/成本：`depth`、`two`、`spent`、`search_shots`、`seconds`。
- 汇总量：各指标均值、中位数、Q1/Q3；`success_1pct` 与 `success_5pct` 为归一化误差不超过 1%/5% 的运行比例。正式版本还应加入配对置信区间和失败类型计数。

## 5. 首轮预检结果（不是性能结论）

任务：6 比特 Heisenberg 链，见 `configs/heisenberg6.task.json` 与 `configs/heisenberg6.resources.json`；精确基态能量 `-9.974308535551685`，需要真实多比特纠缠。总预算 30,000 shots（最终 3,000），种子 0、1、2，batch 128，HEA 2 层，DQAS 4 层。命令：

```powershell
python -m experiments.baselines configs/heisenberg6.task.json `
  configs/heisenberg6.resources.json results/baselines/heisenberg6-30k `
  --methods fixed_hea,random,evolution,m2,dqas `
  --seeds 0 1 2 --budget 30000 --batch 128 `
  --hea-layers 2 --dqas-layers 4 --force
```

| 方法 | 平均归一化误差 | 中位数 | 均值深度 | 均值双门 | 平均消耗 shots | 平均墙钟秒* |
|---|---:|---:|---:|---:|---:|---:|
| fixed_hea | 0.48346 | 0.50314 | 11.0 | 10.0 | 30,000 | 11.09 |
| random | 0.61999 | 0.58316 | 10.3 | 9.0 | 30,000 | 3.47 |
| evolution | 0.45482 | 0.49220 | 10.3 | 10.7 | 30,000 | 4.60 |
| m2 | 0.39576 | 0.41860 | 2.0 | 0.33 | 29,976 | 2.42 |
| dqas | 0.75116 | 0.73288 | 2.3 | 0.67 | 30,000 | 2.42 |

\* 首次运行含 DeepQuantum 导入；墙钟时间随缓存/并发波动，只能作粗略开销记录，不能当作正式速度排名。

读数：在这个低预算、小样本的预检中，M2 的平均误差最低且线路明显更浅、双门更少；但只有 3 个种子、1 个任务，且 fixed HEA 只用了 2 层（受深度/双门上限），无法说明 M2 已在同预算下胜过强固定 Ansatz。DQAS 在这个预算下没有学到有用的结构，也不能据此否定更长训练/更大预算下的 DQAS。所有方法没有运行达到 1% 或 5% 成功率的样本。

原始数字见 `docs/baseline_pilot_heisenberg6/runs.csv` 与 `docs/baseline_pilot_heisenberg6/summary.csv`。

## 6. 正式实验还需补什么

1. 种子扩到 10 个（先 3 个 pilot，避免把 3 个种子当正式结果），任务至少覆盖海森堡、横场 Ising、MaxCut 和 GHZ/W/分布目标，规模 4/6/8 比特。
2. 预算至少三档；用同一实际 shots 曲线比较达到固定误差阈值的时间和 shots，而不是只比较固定终点。
3. 加 ADAPT-VQE（算子池增长）和共享参数 supernet/QuantumNAS 风格基线；固定 Ansatz 加更深的 HEA，确认当前 fixed_hea 不是过弱基线。
4. 报告配对差异（同一任务/种子/初始化）、Wilcoxon 或配对 bootstrap 区间、失败率与结构指标（纠缠、保真度、扇区泄漏），并明确所有方法的批大小/参数更新成本差异。
5. 把“结构探索 vs 参数训练 vs 梯度测量 vs 复评 vs 最终验证”的 shots 构成单独输出，验证有限预算调度真的带来收益。
6. 只有在预注册的指标上得到跨任务、跨种子稳定的优势，才把“有用”写成结论；否则保留负结果并定位是搜索策略、参数优化还是测量预算的问题。

## 7. 复现入口

```powershell
python -m pytest -q tests/test_baselines.py
python -m experiments.baselines configs/heisenberg6.task.json configs/heisenberg6.resources.json outputs/baseline-run --seeds 0 1 2
```

运行单元测试只验证接口、可复现性、账户/约束和汇总字段，不宣称性能。基线实现的完整代码与后续修改都应保持在 `experiments.baselines` 中；外部论文只提供方法类别和评测协议参考。
