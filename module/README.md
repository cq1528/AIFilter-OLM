# module/ — 不确定性感知 AI 自适应滤波模块（v2，PUR-1 域升级版）

## 目录

| 路径 | 内容 |
|---|---|
| `aifilter_v2.py` | 统一入口 `UncertaintyAwareAIFilter`：流式推理 → 收缩校准 → 校准风险 → 共形区间 → 风险门控 |
| `fastfilter.py` | 5 成员 CNN-LSTM 深度集成的批量（成员堆叠）因果流式实现（NumPy float64 参考实现）；SCADE v3 数据流的 Python 镜像见 `code/fastfilter_v3.py` |
| `uncertainty_v2.py` | 收缩拟合、14 维特征、HistGBDT/逻辑回归风险模型、共形分位、Wilson 风险受控阈值、门控函数 |
| `source_domain/` | 交付的冻结源域模型（5×`denoiser_*.pt`）与 `calibration.json`（原标定参数） |
| `models_pur1_seed{0,1,2}/` | 在公开 PUR-1 数据上按 3 个运行段级划分重训练的 5 成员集成（每成员 11,690 参数） |
| `artifacts_pur1_seed{0,1,2}/` | 每个种子：`uncertainty_v2.pkl`（风险模型/校准器/回归器）、`calibration_v2.json`（收缩系数、阈值、共形分位、标定诊断） |

## 快速使用

```python
import sys; sys.path.insert(0, "module")
from aifilter_v2 import UncertaintyAwareAIFilter

f = UncertaintyAwareAIFilter.from_domain("module", seed=0)   # PUR-1 域（v2 全栈）
out = f.filter_sequence(raw)                                  # raw: 1-D 数组（fraction FS）
# 主要输出（逐样本）：
#   out["value"]        最终安全输出（降级时保持上次可信值）
#   out["estimate"]     收缩后点估计 μ̃ = w·raw + (1-w)·μ
#   out["estimate_net"] 基集成均值 μ
#   out["uncertainty"]  集成离散度 σ
#   out["risk"]         校准风险 r_t = P(|e|>2%FS | 特征)
#   out["expected_error"] 预测 E|e|
#   out["ci90_lo/hi"], out["ci95_lo/hi"]  共形区间
#   out["degraded"], out["accepted"], out["low_confidence"],
#   out["held_steps"], out["escalate"], out["shrink_weight"]

fs = UncertaintyAwareAIFilter.source_domain("module")        # 交付冻结源域模型（原标定）
```

## 输出语义（v2）

1. **基集成**：5 成员深度集成逐样本给出 μ、σ、异常概率 `anomaly_prob`、异常修复标志；
2. **收缩校准**：`w = clip(φᵀθ, 0, 1)`，`μ̃ = w·x + (1−w)·μ`（θ 在标定段闭式岭回归求得）；
3. **校准风险**：`r = P(|μ̃−r|>0.02)`（HistGBDT；特征见 `uncertainty_v2.FEATURES`）；
4. **共形区间**：`μ̃ ± q_α·(σ+0.002)`，q_α 存于 `calibration_v2.json`；
5. **门控**：`r > θ_safe` → 降级保持上次可信值（`degraded=True, accepted=False`）；
   `r > θ_flag` → 低置信预警；连续保持 >40 步 → `escalate=True`。

## 三个种子的关键参数（PUR-1 域，标定段拟合）

| 种子 | θ_safe_v2（平衡） | θ_flag_v2 | θ_safe_strict | 严格档标定覆盖率/风险 |
|---|---|---|---|---|
| 0 | 0.640 | 0.300 | 0.280 | 0.780 / 4.9% |
| 1 | 0.603 | 0.290 | 0.329 | 0.829 / 4.8% |
| 2 | 0.662 | 0.310 | 0.330 | 0.811 / 4.8% |

三个种子平均的收缩权重 w：自然工况 0.87 → 白噪 1% 0.35 → 白噪 3% 0.12 → 白噪 6% 0.07
→ 复合极端 0.09（随噪声强度单调下降，见 `results/tables/table2b_shrink_weight.csv`）。

（详见各 `artifacts_pur1_seed*/calibration_v2.json` 与 `results/tables/`）

## 与 SCADE 2020 模型的关系

- SCADE 2020 R2 工程（`scade_verify/seed{s}/AIFilter_SCADE2020/AIFilter.scade`）实现的是**完整数据流**：
  5 成员集成 + 异常修复 + 8 维闭式收缩层 + 14 维闭式逻辑回归风险（`risk_lr`，9 位有效数字折叠常数）
  + 风险回退门控，对应 `fastfilter_v3.FastStreamingFilterV3` 的语义（`fastfilter.py` 只覆盖基集成部分）。
  HistGBDT 风险、共形分位与阈值拟合仍在 Python 离线侧（非安全级）。
- 三个种子在 SCADE Suite 2020 R2 上重新生成 `AIFilter.scade`，`-check` 为 0 error / 0 warning，
  并完成全精度逐点比对（SCADE 输出 CSV 为 `%.15g`，参考为未舍入 NumPy float64）：
  48/48 算例（每种子 16 例，判据 `|Δ|≤1e-5`，布尔/整型全等）；576 个测试区组、1,838,880 样本上
  主输出最大偏差 `2.8e-7`、平均 `5.6e-9`、门控标志 0 分歧、聚合 RMSE 差 `2.7e-12`；
  辅助量 w/risk 在成员近似一致的近奇异区组最大 `1.7e-5`/`1.5e-5`。
  结果见 `results/scade_verify/verification_v3_seed*.json` 与 `results/tables_v6/v6_scade_full_summary.json`，
  步骤见 `scade_verify/README.md`。
- 不确定度 v2 栈（收缩、风险模型、共形、门控阈值）为逐样本可计算的轻量层（8 特征线性 + 150 棵树 GBDT），
  可放在 SCADE 之外的非安全级校准服务中，或按相同公式固化为查找/多项式近似实现。
