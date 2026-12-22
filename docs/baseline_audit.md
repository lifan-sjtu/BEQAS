# 冻结基线审计

基线 8648889e2c3fc99083788732c6145e08a884ffb9，分支 research/trainable-beqas。deqas，Python 3.11.18，DeepQuantum 4.5.0，Torch 2.15.0，NumPy 2.4.6，CPU。

运行 `python -m experiments.audit_baseline`。配置固定为该提交 examples/{pauli,bell} 的 task.json 和 resources.json，seed 42，3000 shots，预留 300，SPSA 一步。两次独立重建的完整记录逐项相同。research/{pauli,bell}.json 保存配置、每次请求和返回的计数总和、事件和结果。两组 Pauli 任务 86 次组调用，能量 −2。Bell 投影 85 次，保真度 1。各支出 2988，余 12 不足整批。与存档线路及复测值一致。两个任务的初始池都包含可达最优解的结构，不能证明搜索有效。

## 两条路径

* 工作台经 solve_task.execute → configuration → SampledObjective.space 初始化并构造变异闭包。unified.search 从前四名随机选亲本，复制三元组列表，插入、替换、删除或重启，再转为 tuple。保留的角度随元组复制，无门 ID。Stream.index 是测量流编号。每个子代重新从 k=1 开始，a=.09、c=.18、offset=0。先双边采样再按分数上升，min 任务由 Objective 将系数与常数一同取负，输出乘 sign 恢复，态和分布分数最大化。
* measure 先按 QWC 分组分配每批 32×组数，再逐组 reserve → sample → commit。采样经 synthesis.simulate 调 DeepQuantum，旋转测量基后做多项分布抽样，态目标用理想投影的二项模拟。策略只见 counts，不得把这种投影成本解释为真实硬件代价。复评按组方差再分配，每轮最多两次。排序后冻结，末次测量不回流，但使用同一 RNG 的后续抽样，未单独派生复测种子。
* 另一条旧实验路径使用 circuits.genome.GateSpec 的 UUID、Candidate.with_theta 和 quantum.spsa.optimize_spsa，后者读取候选累计步数，按能量下降。child 新建候选，不能假定优化器状态自动继承。backends.deepquantum_backend 不在上述工作台调用链中。
* 原测试 30 通过、1 失败，见 research/baseline-tests.txt。test_studio 断言旧页面字段，已改查实际题目输入和模型确认控件。未重跑历史六方法全矩阵、硬件和外部模型。
