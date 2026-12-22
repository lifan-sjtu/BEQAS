# 多起点与机器学习配对研究

[项目成果报告](report.md) · [Word](BEQAS-report.docx) · [PDF](BEQAS-report.pdf) · [协议](../../configs/formal_v3.json) · [上轮协议](../../configs/formal_v2.json)

从 9c848d7 继续开发。三组历史参照和十六组新引擎配置均重新运行。固定预算 10,240、30,720 和 99,840 shots，4、6、8 比特，种子 0–9。横场 Ising、Heisenberg、MaxCut、GHZ、W、线形 Cluster 的定义复用 experiments.matrix.problem。每组三个规模、六个问题族、三档预算，共 54 格，每格 10 条记录。研究本身是同一组测试实例上的后续分析，不视为未见问题族验证。

## 复现

Python 3.11.18，DeepQuantum 4.5.0，Torch 2.15.0，NumPy 2.4.6，CPU。依赖见根目录 requirements.txt。使用干净的项目副本，工作目录为项目根目录。执行驱动会跳过 results/v3 中已完成且通过预算核对的文件；修改设置或代码后请用新的工作副本。

```powershell
conda activate deqas
python -m pytest -q
python -m experiments.v3_matrix reference --workers 4
python -m experiments.v3_matrix matched --workers 6
python -m experiments.v3_matrix controls --workers 3
python -m experiments.v3_archive
python -m experiments.v3_report
```

只复核汇总时直接运行最后一行。报告脚本逐分片检查 SHA256SUMS 和各次支出，独立计算能量参照与归一化尺度。若只想用新引擎设计一条线路，可以运行下列命令，指定未占用的输出目录。单次命令直接使用 DeepQuantum 采样，正式矩阵使用通过数值核对的 DeepQuantum 门矩阵编译路径。

```powershell
python -m experiments.pooled examples/pauli/task.json examples/pauli/resources.json results/my-pool --method both
```

## 可比较的部分

所有方法使用全零初态、Ry/Rz/CX、双向线形硬件、最大深度 10、最多 12 个双门、同一预算与独立验证随机流。正式矩阵无噪声，上一轮噪声记录见 [v2](../formal_v2/README.md)。参考能量不参与搜索，态投影用计费的二值试验模拟，不含实际硬件制备投影的成本。

- frozen 是冻结池式搜索，保留原有动作概率、32 shots/组、筛选和复评；v2 复跑上轮新版；v2_starts 仅给上轮新版加入多起点筛选。三者只作为系统参照。
- 新引擎每次评估空线路、每条线 Ry(π/2) 和 Ry(π/2) 加 CX 链。除 coarse 外，所有新引擎方法按格对齐初始采样结果和成本。single 只保留一个候选。候选按样本损失加 0.5 倍估计标准误排序，使用长度和 ID 破同分。相同线路去重并按 shots 累积独立观测。前三名在冻结前用新样本等额复评，接近预算边界时各项可相差 1 shot。赛前评估不计入独立验证。
- 结构动作池包括追加、删除、替换、重连、继续训练和基于 Ry(π) 的随机乘积态重启。每类抽至多一个合法候选，相同约束并不意味着在已分叉的历史上抽到同一个候选。默认结构变化保留未改门的角度但重置步数，继续训练保留累计步数。子代先局部试训，可再全局训练。
- 搜索上限为总量的 80%，未填满的整包余量进入末轮复评，最终独立验证固定 10%。候选池最多 8 条，从前 4 名均匀抽亲本。三档批大小为 128、192、384。探索、训练、复评分别占 4、8、6 批。探索和复评通常各训练一次，训练包通常三次；无参数时剩余费用均分给父子新评估。每次探索仍有两个性能观测，不能将包数等同于门数或量子调用数。
- 结构网络是在线 PyTorch MLP，预算调度为分动作线性置信上界；均从零历史开始，无跨实例预训练。信号使用已付费双边差与合并标准误的比值。两者的反馈均为父子损失差减 0.25 倍合并标准误，除以目标尺度，再乘以 4 批费用与实际费用之比。调度更新时截断到 [−1,1]。信号仅作特征，不强制删门。独立随机流分别用于亲本、变异、重启、动作、调度、扰动、末轮复评和最终验证。

## 对照定义

|配置|说明|
|---|---|
|random|结构动作与可支付预算包均匀随机|
|structure|学习结构，随机预算|
|allocation|随机结构，学习预算|
|both|同时学习结构和预算|
|locked_structure|结构网络学习率为零，保留回放、初始权重和抽样，预算正常学习|
|locked_budget|不更新预算估计，保留探索概率及平分时首项优先顺序，结构正常学习|
|short / uniform_short|固定四批，分别用学习和随机结构|
|rule|学习结构，停滞先复评、信号强则训练，否则短包|
|classic|共同引擎下的原算法风格对照。重启合法时分配 22% 概率，其余均匀，固定短包。不是原算法逐行复刻|
|single / no_restart / no_race|分别只留一条、移除重启、取消前三复评并将搜索上限改为 90%|
|inherit / coarse / no_signal|分别继承累计状态、改回上轮批大小、移除方向信号特征|

## 数据说明

[逐次记录](runs.csv) · [分格均值及标准差](cells.csv) · [汇总](overall.csv) · [配对效应](effects.csv) · [每格配对](paired.csv) · [种子效应](seed_effects.csv) · [动作分布](actions.csv) · [学习轨迹](learning.csv) · [预算轨迹](trajectory.csv) · [原始记录](raw/)

每个 XZ 分片是 JSON Lines，按组别、比特数、问题族命名，含候选、动作、费用和终末统计。norm 为能量差除以非恒等项系数绝对值之和，态任务为 1−保真度。success 指绝对归一化误差不超过 0.05。calls 是分组采样批次数，two_shots 是双门重复执行数估计。冻结算法的 decisions 为轨迹点数，其他方法为决策数。历史方法不适用的新池指标留空。学习耗时为更新计时而非全部经典时间，进程并发使墙钟时间不宜直接用于速度排名。

![配对与预算构成](comparison.png)

![搜索与学习轨迹](curves.png)

轨迹记录的是当前被选线路的带噪估计，具有选择偏差，不能替代最终复测。按步数画出的奖励只覆盖仍在运行的样本。
