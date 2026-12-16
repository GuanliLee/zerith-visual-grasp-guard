# B 组训练参考源码

`train_refusal.py` 实现 B 组采样和续训，`native_windows.py` 负责加载并编码动作窗口，`extract_native.py` 从通过原生审核的轨迹生成窗口文件。

续训脚本依赖原始 π0.5/OpenPI 训练工程里的 `common`、`data_pipeline`、`train.Policy`、配套父权重校验接口和数据。用原环境提供 `preflight_left.PARENT` 及 `PARENT_SHA`。这里归档训练逻辑供核对实验，快速开始仅需 NumPy。训练配置和独立评估见[实验报告](../../docs/EXPERIMENT.md)。
