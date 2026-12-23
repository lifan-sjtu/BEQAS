# 阶段一自演化量子线路搜索报告

## 1. 范围与结论

本阶段按 `指导书.md` 的 A–D 要求，在保留旧 GA/M2 路径的前提下新增了一个面向有限预算的自演化求解循环。实现目标是：参数状态跨动作持续存在，线路结构可以增删/替换/重连/重组，任务编码利用 Hamiltonian 相互作用图，结构策略使用带合法掩码的 PyTorch 策略学习，所有在线评估经过同一个 shot 账本，最终测量独立预留且不参与选择。

目前完成并验证的是：

- A. 持久累积 SPSA 与独立 `train` 动作；
- B. 高能门池、零角恒等、RXX/RYY/RZZ/SWAP 原生展开、可变长结构动作、合法掩码和资源预留；
- C. 任务/线路/状态/动作特征，含局部 X/Y/Z、边上 XX/YY/ZZ、混合 Pauli 项和高阶项计数；
- D. masked softmax 策略、REINFORCE 更新、奖励置信度/资源成本项、保存/恢复和 M0–M4 同预算切换。

**证据边界**：本轮完成了 8 比特 Heisenberg E1/E2 的 100,000-shot、单种子（42）pilot，以及单元/集成测试；尚未完成指导书要求的 1,000,000-shot、种子 42–46 的正式矩阵，因此结果只用于检查链路、计费、合法性和方法可区分性，不能作为“已优于固定 HEA/演化搜索”的性能结论。

## 2. A：持久参数与自适应 SPSA

实现位于 `src/beqas/optimization/adaptive.py`，接口为：

```python
AdaptiveSPSA(a=.09, c=.18, alpha=.602, gamma=.101, offset=0,
             min_snr=0.0, max_shots=8192, max_retries=1)
step(trial, meter, rng, active=None, stage="train", min_snr=None)
```

每个参数按 `trial.steps + 1` 使用累计步数，而不是每次结构动作重新从第 0 步开始；`k` 同时进入 `a_k`、`c_k` 和 shots 调度。`AdaptiveSPSA` 构造默认 `min_snr=0.0`，`run_phase1`/CLI 默认 `min_snr=0.5`；当 `min_snr>0` 时，梯度估计的标准误与梯度分量 SNR 会写入 `trial.gradients`/`gradient_history`；低 SNR 时先重试增加 shots，达到 `max_retries` 后返回不更新，避免把噪声方向当作参数更新。

`Trial` 新增 `spsa_state`，在 `Trial.child` 中按保留门 ID 过滤继承；`steps`、`moments`、`shot_adaptive` 也按同一规则继承。`train` 是一个真实的独立动作，走 `AdaptiveSPSA.step`，不会再被当成无成本的空动作。M0 固定 Ansatz 基线使用 `ParameterOptimizer("spsa")`，M1–M4 使用 `AdaptiveSPSA`；M0/M1 都执行相同的 `initial_steps` 轮数，以保持消融公平。

## 3. B：结构动作、门池与资源约束

- `src/beqas/circuits/operator_pool.py` 提供 `RX/RY/RZ` 单比特旋转、`RXX/RYY/RZZ` 双比特旋转、`CX/CZ/SWAP` 原生门和 `H/X/Y/Z/S/T` 非参数门。非原生门按精确恒等式降阶：`RZZ = CX-RZ-CX`，`RXX = H-H-RZZ-H-H`，`RYY = S†-H-RZZ-H-S`，`SWAP = CX-CX-CX`。`lower_gates`、`count_resources`、`legal_circuit` 和 `as_qasm` 共用这套定义。
- **零角资源预留**：插入的零角 `RZZ/RXX/RYY` 在参数训练前看起来像恒等门。为避免候选选择时错误计为 0 深度/0 双门，训练和合法性检查使用 `keep_identity=True` 保守预留完整资源；只有在实际降阶输出/QASM 统计时才允许零角模块消失。此修复避免了“候选合法、训练后越界”的漏洞。
- `src/beqas/circuits/structure.py` 支持 `train`、`delete`、`replace`、`rewire`、`move`、`add_rotation`、`add_entangler` 和 `recombine`。新旋转门从 0 角度开始；父代在应用动作前保持不变，子代获得新门 ID；`recombine` 从 donor 池复制连续 segment，按 donor 片段精确拼接并重新做合法性检查。
- 每次动作后使用 `legal_circuit` 检查门集、比特范围、耦合边、深度和双比特门上限。`count_resources` 与 `legal_circuit` 支持原生门集合，避免把高层模块错误地当作零成本。
- 当前资源约束测试包括 RXX/RYY/RZZ/SWAP 状态等价、零角预留、重组片段精确性、动作幂等/父代不变和 M2–M4 最终线路合法性。

## 4. C：任务、线路与动作编码

`src/beqas/learning/encoders.py` 只读取任务规格、Hamiltonian 项和请求的资源上限，不读取精确态矢或最终答案。

- `pauli_axis_strengths(objective, n)` 返回：局部 X/Y/Z 权重、边上 XX/YY/ZZ 权重、混合双比特权重和高阶/总权重。高阶项不被丢弃；它们仍进入总权重和 `local_n/pair_n/high_n` 特征。
- `task_features`（`TASK_DIM = 24`）包含任务类型、比特数、预算、深度/双门上限、硬件边密度、初态权重、项系数统计、局部/双比特/高阶项比例、目标峰值/熵，以及局部 X/Y/Z、边上 XX/YY/ZZ 和混合边比例。没有硬件边时仍能生成有限特征；不同比特数的任务使用同一维度。
- `action_features`（`ACTION_DIM = 40`）包含动作类型 one-hot、门类型、比特/位置、预计资源差、零角、原生性、耦合强度、局部强度，以及当前动作的局部轴、边轴和混合轴特征。`rxx` 在 XX 任务上、`rzz` 在 ZZ 任务上会有不同的可解释特征；`cx/cz/swap` 也能读取最大边轴。
- `circuit_features`/`state_features`（`STATE_DIM = 38`）读取线路门数、深度、双门、参数量、门/边覆盖、历史损失、SE、剩余预算等搜索层状态。

## 5. D：策略、奖励与统一循环

`src/beqas/learning/structure_policy.py` 实现一个小型 PyTorch 双层 MLP：

- state 分支和 action 分支分别编码后相加评分；
- 对 `candidate_actions` 返回的动作应用合法掩码，再做 masked softmax；
- `choose` 返回动作索引和概率；`update(reward)` 使用带 EWMA baseline 的 REINFORCE，记录 `advantage/loss/entropy/baseline/updates`；
- `discard` 用于预算不足、动作非法或比较不完整时丢弃已记录 `log_prob`，避免污染梯度；
- `save/load` 保存权重和更新计数；策略检查点只在测试中保存到临时目录，搜索中没有读取任何外部答案。

`src/beqas/learning/reward.py` 的奖励包含：

- 父子损失差的归一化；
- 按 `parent_se/child_se` 计算的 95% 不确定度；置信区间跨 0 时信心减半；
- 实际 `shots_used` 的归一化；
- 深度和双比特门增长的惩罚（资源缩短不惩罚）；
- 最终裁剪到 `[-clip, clip]`。

`src/beqas/search/phase1.py` 的统一循环：

1. 建立初始线路，先用 `Meter.assess` 得到初始 loss/SE；
2. 执行 `initial_steps` 训练；
3. M0/M1 只训练参数；M2/M3/M4 每轮由候选动作生成器产生合法动作，再根据方法选择动作；
4. 父代和子代在比较前接受相同的 `local_steps`（父代无参数、子代有参数时允许子代单独训练；比较不完整时保留父代并丢弃策略样本）；
5. 用同一次数 `eval_shots` 评估父子，计算结构奖励并按置信度选 leader；
6. 把最新的 8 个 leader 放入 donor 池，供 `recombine` 使用；
7. 训练动作、结构奖励、策略样本和梯度记录全部写入 `trace`/`history`/`architecture_history`/`policy_history`/`gradient_history`；
8. `patience` 在最近窗口没有超过 `min_improvement` 的改进时提前停止；默认值为 0（关闭），以便固定预算基线耗尽搜索预算，可用 `--patience 20` 显式开启；
9. 搜索结束后由 `Meter` 预留的 final reserve 做独立最终测量；精确指标只在冻结后由 `objective.diagnostics` 计算。

`run_phase1` 返回线路、参数、QASM、搜索与最终 loss/SE、spent/final、资源统计、诊断、完整历史和各阶段日志。`experiments/phase1.py` 把每个运行写成 `best_circuit.qasm`、`parameters.json`、`energy_history.csv`、`gradient_history.csv`、`architecture_history.jsonl`、`policy_history.csv`、`budget_usage.json`、`validation_report.json` 以及 `task.json`/`resources.json`/`result.json`，根目录写 `baseline_comparison.csv/json`。

## 6. 8 比特 Heisenberg pilot

配置：`configs/heisenberg8-e1.task.json`、`configs/heisenberg8-e2.task.json`、`configs/heisenberg8.resources.json`。2×4 网格，8 比特，初始 `00000000`；E1 有 46 项，E2 有 64 项；每作业 3 个 QWC 测量组。精确能量：

- E1：`E0 = -18.538323615676838`，`Emax = 14.294666550813128`；
- E2：`E0 = -15.39704341309662`，`Emax = 18.14100198091701`。

运行方式（100,000-shot pilot）：

```powershell
python -m experiments.phase1 configs/heisenberg8-e1.task.json `
  configs/heisenberg8.resources.json results/phase1-heisenberg8-e1-100k `
  --methods M0,M1,M2,M3,M4 --seeds 42 --budget 100000 --batch 128 `
  --max-iterations 200 --min-snr 0.5
```

最终 pilot（种子 42；每个方法 `final = 10,000`，`spent <= 100,000`，最终线路均满足 `depth <= 60`、`two <= 80`）：

| 任务 | 方法 | 确认能量 | 归一化误差 | 深度 | 双门 | 步数 | spent |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | M0 | -9.3611 | 0.2796 | 1 | 0 | 201 | 87,312 |
| E1 | M1 | 8.1082 | 0.8102 | 1 | 0 | 13 | 100,000 |
| E1 | M2 | -5.2653 | 0.4038 | 12 | 8 | 30 | 100,000 |
| E1 | M3 | -9.8019 | 0.2654 | 26 | 17 | 30 | 99,856 |
| E1 | M4 | -2.9141 | 0.4797 | 13 | 14 | 23 | 100,000 |
| E2 | M0 | -5.7986 | 0.2844 | 1 | 0 | 201 | 87,312 |
| E2 | M1 | -3.4710 | 0.3580 | 1 | 0 | 27 | 100,000 |
| E2 | M2 | -2.0085 | 0.4025 | 3 | 2 | 12 | 100,000 |
| E2 | M3 | -2.2697 | 0.3939 | 8 | 4 | 11 | 100,000 |
| E2 | M4 | -6.7051 | 0.2589 | 33 | 27 | 42 | 100,000 |

原始表见 `docs/phase1_pilot_heisenberg8/e1.csv` 与 `e2.csv`（由最终运行目录的 `baseline_comparison.csv` 复制）。本轮只有单种子 pilot：E1 的 M3 与 E2 的 M4 是各自最低归一化误差，但 M4 在 E1 上较差，不能据此宣称学习策略或任何方法具有统计显著优势。在正式 5 种子/1,000,000-shot 矩阵前，不应把单种子的均值或排名写成显著性结论。

## 7. 复现与限制

- 测试：`pytest -q`；新增阶段一测试在 `tests/test_phase1.py` 与 `tests/test_operator_pool.py`。
- 当前未完成：5 种子 × 1,000,000 shots 的正式矩阵、ADAPT-VQE/supernet/固定 HEA 的完整对照、M3 任务先验在不同耦合类型上的 10 种子验证、M4 策略在 E1/E2 上的泛化、真实硬件和工作台噪声配置。
- 边界：M0 是固定线路 + SPSA；M1 仅参数训练；M2 是随机合法结构动作；M3 是任务图启发式；M4 才是学习策略。不得把 M4 的单次 pilot 优势表述为已证明的通用收益。
