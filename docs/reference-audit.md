# 参考仓库审计

审计时间：2026-12-16。提交号来自远端 HEAD，许可证来自 GitHub 仓库元数据。这里只借鉴公开设计和接口，不复制参考仓库源码。`NOASSERTION` 或空白表示仓库元数据不能确认许可证，在进一步人工核对前不得复用代码。

> 历史状态说明（2026-12-23）：本表保留 2026-12-16 的早期调研记录；其中部分仓库星标低、许可证未声明或为 AGPL，只作为历史审计，不再是当前实现来源，也不应作为算法依据。当前高星源码审查、commit、许可证和落地映射见 [reference_code_review.md](reference_code_review.md) 与 [algorithm_mapping.md](algorithm_mapping.md)。未进入该审查的仓库（包括 clone 失败的 TD-QAS、EVOVAQ、awesome-QAS 等）不能声称已阅读或已使用。

| 仓库 | HEAD | 许可证 | 本项目用途 |
|---|---|---|---|
| [TuringQ/deepquantum](https://github.com/TuringQ/deepquantum) | `6bf27003994332c5634a69dbc0d360fa9464b444` | Apache-2.0 | 主量子线路框架、测量语义 |
| [cesar-hernando/Genetic-Algorithm-Quantum-Circuits](https://github.com/cesar-hernando/Genetic-Algorithm-Quantum-Circuits) | `4de9ce552c9bcda0f39839d8109a59bf27a3df12` | 未在元数据声明 | 门序列和变异思路 |
| [measurement-reduction-adapt-vqe](https://github.com/azhar-ikhtiarudin/measurement-reduction-adapt-vqe) | `16e5eaa2bafa5808737ef0af01964712dd848605` | Apache-2.0 | 测量分配/复用概念 |
| [Quantum_architecture_search](https://github.com/yuxuan-du/Quantum_architecture_search) | `429be34bd7ccce60453344a3e72f05fba07dde1e` | NOASSERTION | 搜索空间与实验设计 |
| [RL-Quantum-Measurement-Optimization](https://github.com/Linghua-Zhu/RL-Quantum-Measurement-Optimization) | `1cd0061f38d0f055c670aa607941dc3f688f31c8` | MIT | 动态 shots 分配思路 |
| [EVOVAQ](https://github.com/Quasar-UniNA/EVOVAQ) | `0932bd79b8959a3ec71f2c7ba51694332997eb44` | MIT | 演化 VQA 结构 |
| [Evolving_Quantum_Circuits](https://github.com/tandeitnik/Evolving_Quantum_Circuits) | `c54e4bf05ff82ecafbbf00270397ddb98a55b492` | MIT | 线路演化表示 |
| [torchquantum](https://github.com/mit-han-lab/torchquantum) | `8dc3255c51477dd4c28892049571df032c77e2ff` | MIT | PyTorch 量子模拟接口对照 |
| [quantum-incremental-execution](https://github.com/GBisi/quantum-incremental-execution) | `e0368ef683c566ca9d1eace0878fa9d72dedf319` | AGPL-3.0 | 增量执行概念；不复制代码 |
| [Quantum-Optimization-using-Evolutionary-Algorithms](https://github.com/sarwarisak/Quantum-Optimization-using-Evolutionary-Algorithms) | `ac74dbcce5920401d0fbea1c5a3141a5bd54d41d` | 未在元数据声明 | 演化实验参考 |
| [awesome-QAS](https://github.com/Aqasch/awesome-QAS) | `359d08c38362fba5d70b4eef9673b4bac6fa1ecf` | 未在元数据声明 | QAS 文献索引 |
| [OpenFermion](https://github.com/quantumlib/OpenFermion) | `3da8ac07e06052b8f946afb816d89e3cf49e2353` | Apache-2.0 | 未来 H2 扩展；首版不依赖 |

DeepQuantum 实际锁定为 PyPI `4.5.0`，其公开文档确认 `QubitCircuit`、`ry/rz/cnot` 和 `measure` 的接口。本项目仍通过 P0 测试实测 q0 位于计数字符串左端、CNOT 方向及 X/Y/Z 基变换。

