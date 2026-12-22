# 研究分支成果与复核

[项目成果报告](report.md) · [Word](BEQAS-report.docx) · [PDF](BEQAS-report.pdf) · [任务与预算矩阵](../../configs/formal_v2.json) · [训练先验及校准结果](../../configs/calibrated_v2.json)

起点为 414a19c，冻结求解器来自 8648889。运行环境为 Windows，deqas，Python 3.11.18，DeepQuantum 4.5.0，NumPy 2.4.6，PyTorch 2.15.0。沿用根目录的 requirements.txt。研究路径不覆盖原工作台。

## 核心证据

![正式测试与分配记录](study.png)

图中上排是预算与复测误差、30,720 档搜索过程的采样误差。过程曲线为最近一次已记录的选优损失，含选择偏差，不是独立复测。左下统计工作包总费用，每个包也包含比较测量，不能作为直接探针费用。右下只统计走到该步的运行。

- [runs.csv](runs.csv) 为 10,500 次逐运行记录，包含 240 次加噪实验。loss 是最小化损失，态任务为负保真度。group_calls 是组批调用次数，two_shots 是逻辑双门数乘 shots。seconds 为进程内运行时间，learning_seconds 只含网络训练和调度参数更新时间。
- [cells.csv](cells.csv) 为 1,026 个无噪声配置的均值和样本标准差。[paired.csv](paired.csv) 为各格相对 v2 的配对差。[overall.csv](overall.csv) 的 sd 是按种子汇总后的差值标准差，并非单次误差标准差。[contrasts.csv](contrasts.csv) 采用左减右。[noise_paired.csv](noise_paired.csv) 以 blind 为参照。[pool.csv](pool.csv) 单列事后 360 次起点实验。
- [actions.csv.gz](actions.csv.gz) 记录候选及动作摘要，信号尺度在旧探针和新版之间不同。更详细的反馈、被拒绝候选与逐组账本保存在 [raw](raw/)。冻结求解器采用自有事件格式，没有 bandit 决策，不能解读为没有搜索。
- [tests.txt](tests.txt) 保存测试结果。[早期诊断研究](../research/analysis.md) 包含固定结构误差、理想方差与 SNR、旧实验失败分析。早期协议不同，不并入正式主矩阵。

## 方法与消融编号

|标签|配置|
|---|---|
|frozen|冻结原搜索、原初始池和每组 32 shots；末次使用统一的独立随机流|
|fixed / random / evolution / adapt|固定旋转层 SPSA、随机变异、锦标赛变异、计费式末端旋转筛选|
|dynamic|随机动作加启发式追加训练|
|no_probe / cost / shadow / feature / full|旧学习策略，顺序恢复独立流付费探测、共用随机流、信号特征、强制干预|
|v2|跨规模训练的上下文预算先验、在线更新、结构 MLP、信号与干预|
|no_signal|去掉方向信号及依赖信号的探针和保护|
|no_guard|保留信号特征，去掉保护与专门探针|
|no_budget / static_v2|启发式选择工作包或固定每次四批；保留结构策略和信号保护|
|no_policy_v2|在合法动作中均匀抽样，仍学习预算|
|no_memory|结构变化后重置优化器状态，保留未变门角度|
|cold|不载入预算先验，仍在线学习|
|blind|理想有限采样搜索，同一末端信道验证|

v2 的预算选择器给每个动作维护正则化线性回归，加入 0.12 倍不确定性奖励，并以 15% 概率均匀探索合法动作。上下文含规模、剩余比例、损失、不确定性、停滞、方向信号和深度。反馈为 (父损失−子损失−0.25×合并标准误) 除以目标尺度，再乘以 4 个批次与实际开销的比值，截断到 [−1,1]。架构策略单独运行，采用 PyTorch MLP。SPSA 双边损失差除以合并采样标准误衡量局部信号。低信号且连续两轮未明显改善时，优先尝试增加、替换、重连。单独位移只在选中探测包时执行，额外成本为 2 批。保留父代参与等额比较，所有方法最终确认在冻结后执行。

CPU 采样用 DeepQuantum 的 H、CX、Ry(π)、Rz(π) 门矩阵构建数值内核。旋转利用 U(θ)=cos(θ/2)I+sin(θ/2)U(π)。缓存只保存模拟端概率，每次都重新抽样并完整计费。态投影采用模拟二项试验，未计入硬件投影制备成本。噪声放在整条线路末端，每个比特按相同 p 依次退极化、振幅阻尼、相位阻尼。布洛赫向量收缩因子 (1−4p/3)(1−p)，Z 额外偏移 p。最后读出误差按位翻转，GHZ 按二值投影翻转。已与直接 DeepQuantum 密度矩阵核对。不是逐门或校准自真实硬件的噪声。

## 复现实验

在仓库根目录，使用干净工作副本。工作文件会写入 results/matrix-v2；相同路径已有运行会核对预算后复用，修改配置时应改用全新的输出位置。不要混用不同配置的历史缓存。脚本将覆盖分支中的校准配置和汇总文件。只复算统计时无需搜索，直接执行最后两条命令即可。

```powershell
conda activate deqas
python -m pytest -q
python -m experiments.calibrate
python -m experiments.matrix legacy --workers 6
python -m experiments.matrix adaptive --workers 4
python -m experiments.matrix noise --workers 3
python -m experiments.initial_pool
python -m experiments.formal_report calibration
python -m experiments.formal_report legacy
python -m experiments.formal_report adaptive
python -m experiments.formal_report noise
python -m experiments.formal_report aggregate
python -m experiments.pool_report
```

训练集与验证集分别为 3、5 比特，各覆盖 6 族。两者种子范围分别为 30–34、40–44。阈值按验证集均值选择。正式矩阵由 4、6、8 比特和种子 0–9 构成。预算对应批次为 10240/256、30720/384、99840/768，冻结方法除外。预算间批次也在变化，不应把差异仅归因于总 shots。实验自动化不访问 API Key。表格和正文使用非同一层次的统计量，复核时应优先使用逐运行数据。

原始分片以 XZ 压缩，Python 可用 lzma.open(path, "rt") 逐行读取 JSON。train.xz 与 validation.xz 每行为文件名和记录对，pool-*.xz 是事后复核；其余按方法组、规模与问题族组织。Word 排版脚本 experiments/export_findings.py 另需 python-docx，生成文档不属于算法运行依赖。
