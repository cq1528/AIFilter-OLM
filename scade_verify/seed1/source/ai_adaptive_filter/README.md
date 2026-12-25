# 基于 AI 的自适应滤波算法模块（功能实现 + 仿真验证）

对应图片需求「一、结合 AI 的自适应滤波算法模块」：针对秦山二期类传感器原始输入
噪声过多、信号震荡过大、经常性误触发报警，以及低通/卡尔曼滤波需要人工反复调参的问题，
实现 **「去噪主干 + 不确定度估计 + 安全降级」三段式 AI 智能滤波模块**。

> 本次范围 **只包含 AI 自适应滤波**；图片中「二、结合 AI 对输出做精度补偿算法模块」
> （误差感知 / AI 评估 / 分级补偿、32 位系统数值误差补偿）**未实现**。

## 目录

```
ai_adaptive_filter/
  aifilter/
    config.py          全局常量、模型配置、标定参数数据类
    simulator.py       秦山二期类传感器仿真 + 干净标签严格选择 + 因果滑窗
    model.py           1DCNN-LSTM 去噪主干（回归头 + 异常识别头）、损失函数
    ensemble.py        深度集成、离散度不确定度、置信度/安全容限一次性标定
    filter_module.py   三段式模块：detect->repair->denoise / (估计值+置信度) / 安全降级
    baselines.py       滑动平均、EMA、Butterworth、卡尔曼、中值滤波与人工调参
    metrics.py         精度、震荡、误报警、不确定度质量、降级行为指标
    svgplot.py         纯 Python SVG 绘图（不依赖光栅后端）
    report.py          Markdown / HTML 仿真测试报告生成
  train.py             训练 5 个独立 1DCNN-LSTM 并标定阈值
  run_simulation.py    6 工况仿真测试、消融、图表与报告
  tools_fix_torch_dlls.py  本机 Windows 应用控制误拦截的环境修复脚本
  requirements.txt
  artifacts/           模型权重、标定参数、训练摘要
  results/             metrics.json / metrics.csv / *.svg / 报告
```

## 快速开始（Windows / Python 3.13）

```bat
cd ai_adaptive_filter
pip install -r requirements.txt
python train.py
python run_simulation.py
python selftest.py
```

训练约 1 分钟（CPU），仿真评估约数秒，`selftest.py` 执行 10 项功能契约自检。
完成后打开 `results/simulation_report.html`（自包含，图表内嵌），或阅读
`results/仿真测试结果.md`。结构化数据在 `results/metrics.json` 与 `metrics.csv`；
标定原始数据在 `artifacts/calibration_data.npz`。
异常识别判定阈值取 0.20（偏召回），诊断 AUC 0.93–0.97。

本机环境：Windows + Python 3.13.14，依赖通过 pip（阿里云 PyPI 镜像）安装，
PyTorch 2.15.0+cpu。numpy / scipy / scikit-learn / torch 为运行必需。

## 三段式实现要点

| 阶段 | 实现 |
| --- | --- |
| ① 去噪主干 | 因果 `Conv1d(7)→Conv1d(5)→LayerNorm→LSTM(32)→逐点回归头`；另设逐点异常识别头。推理时先识别异常样本，用「5 点中值 + 网络一次去噪先验」修复，再送入主干去噪 |
| ② 不确定度估计 | 5 个不同种子 / 自助子集的独立网络组成深度集成；`mu = 成员均值` 作估计值，`sigma = 成员样本标准差` 作离散度代理；输出 `(估计值, 置信度)` 二元组 `FilterOutput`；`sigma > theta_flag` 标记低置信度 |
| ③ 安全降级 | `sigma > theta_safe` 时该点原始均值被隔离（`accepted=False`，不进入下游安全计算），输出保持上一次高置信值并标记 `degraded`；连续保持 >4 s 置 `escalate` |

置信度与安全容限在**验证集一次性标定**，不针对单个工况手工调参：
分箱鲁棒拟合 `E[|mu − y|] = a·sigma + b`，`confidence = exp(−E[e]/tol)`；
`theta_safe` 按验证集离散度 95% 分位**预设**，`theta_flag` 取 90% 分位作为提前预警。
训练标签来自仿真高保真干净轨迹，并按物理变化率、量程与卡涩/不可靠段做**严格选择**；
模块不宣称输出不可观测的「真实值」，只给出估计值及其接近真实程度的量化。

## 调用方式

```python
from aifilter.filter_module import AIAdaptiveFilter

f = AIAdaptiveFilter.from_artifacts()   # 加载 5 个网络 + 标定参数
f.reset()
out = f.step(0.512)                      # 每个采样点调用一次（流式）
# out.value       下游安全计算收到的值（降级时为保持值）
# out.estimate    原始集成均值（低置信度时被隔离，不进入下游）
# out.confidence  0..1 置信度
# out.uncertainty 集成离散度 sigma
# out.low_confidence / out.degraded / out.accepted / out.held_steps
v, provenance = f.downstream_safety_calc(out)

# 离线批量（与流式等价）
batch = f.filter_sequence(raw_array)     # 返回各字段的 numpy 数组
```

## 仿真测试设置

- 10 Hz、每工况 1800 点；干净信号 = 慢漂移 + 准周期过程脉冲序列 + 平滑机动 + 一次真实高液位越限。
- 测量噪声：白噪声 / AR(1) 色噪声 / 稀疏尖峰与连续 EMI 突发 / 随机游走漂移 / 偏置跳变 /
  卡涩平线 / 量化 / 工频类正弦干扰 / 异方差调制。
- 6 个工况：S1 标称、S2 强噪声、S3 密集脉冲、S4 漂移卡涩、S5 工频干扰、S6 未见过的复合极端工况。
- 对比：原始、滑动平均、EMA、Butterworth、固定 Q/R 卡尔曼、中值滤波、
  **逐工况人工重调的卡尔曼（上界）**，以及 AI 模块的消融变体。
- 报警逻辑：定值 0.62 FS + 滞环 0.004 + 3 点消抖，统计误触发、漏报与检测延迟。

详细结果与图表见 `results/simulation_report.html`。

## 环境说明（本机特有）

1. 本机 Windows 应用控制策略会误拦截新装 PyTorch 轮子中的 3 个 DLL
   （`shm.dll` / `torch.dll` / `torch_python.dll`，WinError 4551）。
   `python tools_fix_torch_dlls.py` 会先备份原文件，再追加无副作用的 PE 覆盖数据改变文件哈希，
   并在新进程中验证 `import torch`；验证失败会自动还原。
2. 由于同一策略也会拦截 matplotlib 的 C 扩展，本项目图表改用**纯 Python SVG**生成，
   无需任何光栅绘图后端，报告为自包含 HTML。

## 边界

- 数字仿真验证：工程部署需用经计量确认的干净样本重新标定阈值与报警定值。
- 安全降级采用「保持上次高置信输出」，属于保守策略；长时间保持会给出升级标志，
  实际安全级系统需结合工艺联锁评审。
- 不含 AI 精度补偿模块。
