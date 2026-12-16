# BEQAS

面向有限量子计算预算的自演化量子线路搜索（Budget-aware Evolutionary Quantum Architecture Search）。项目以 DeepQuantum 为唯一必需量子框架，所有搜索决策只使用有限 shots 采样；精确状态向量只在隔离的离线评价进程中使用。

## 环境

```powershell
conda create -n deqas python=3.11 pip -y
conda activate deqas
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
```

本项目已经按上述方式创建 `deqas` 环境。若 PowerShell 尚未初始化 Conda，也可用 `conda run -n deqas <命令>`。

## 快速运行

先用小预算验证完整链路：

```powershell
conda run -n deqas python -m experiments.run --config configs/smoke2.yaml --seed 42
```

运行 4 比特主配置：

```powershell
conda run -n deqas python -m experiments.run --config configs/ising4.yaml --seed 42
```

对照/消融可通过 `--method B0|B1|B2|M1|M2|A1` 切换。每次运行在 `results/` 下保存：解析后的配置、逐事件日志、预算账本、冻结线路 QASM/JSON、有限 shots 与离线精确指标、收敛图和依赖版本。

批量公平对照：

```powershell
conda run -n deqas python -m experiments.batch --config configs/ising4.yaml --methods B0 B1 B2 M1 M2 A1 --seeds 0 1 2
conda run -n deqas python -m experiments.summarize --root results
```

## 已实现范围

- P0：变长线路编码、合法性/深度/CNOT 约束、DeepQuantum 有限 shots 后端、QWC 分组、组内协方差统计、统一幂等预算账本、缓存隔离与独立精确诊断。
- P1：固定 Ansatz VQE（B0）、随机结构搜索（B1）、均匀预算演化（B2）、SPSA 与稳定 gate ID 参数继承。
- P2：不确定性感知追加测量（M1）、组间方差分配（M2）、关闭继承消融（A1）。
- 工程交付：统一 CLI、JSONL/CSV/QASM/图表输出、核心测试、配置与参考仓库审计。

M3 自适应变异、H2、噪声和真实硬件属于任务书中的可选扩展，本版未把它们标为已完成。

## 设计边界

搜索包不会导入 `beqas.analysis.exact`。DeepQuantum 后端内部可以从状态向量构造有限 shots 随机样本，但只向上层返回计数，搜索器无法读取概率或精确期望值。最终确认在选择冻结后进行，禁用历史缓存，且确认结果不触发重新选择。

详细说明见 [设计文档](docs/design.md)、[参考仓库审计](docs/reference-audit.md) 与[双规模实际预检结果](docs/preflight-results.md)。

