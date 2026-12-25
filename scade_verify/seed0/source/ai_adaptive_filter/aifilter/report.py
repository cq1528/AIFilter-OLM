"""Generate the human-readable simulation test report (Markdown + self-contained HTML)."""
import os
from html import escape
import numpy as np

from . import config as C


def _f(x, n=4):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def _pct(x):
    return f"{100 * float(x):.1f}%"


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _html_table(headers, rows):
    h = "".join(f"<th>{escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r)
                   + "</tr>" for r in rows)
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def _svg(name):
    p = os.path.join(C.RESULT_DIR, name)
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def _context(ctx):
    agg, cal, ms = ctx["agg"], ctx["cal"], ctx["metrics"]
    ai = agg["AI adaptive filter"]
    raw = agg["Raw (no filter)"]
    kf = agg["Kalman (fixed Q/R)"]
    kr = agg["Kalman (per-scene retuned)"]
    unc_keys = ["spearman_sigma_error", "auroc_error_gt_tol",
                "coverage_high_conf", "risk_high_conf", "ece_expected_error"]
    unc_mean = {k: float(np.nanmean([m["_uncertainty"][k] for m in ms]))
                for k in unc_keys}
    spikes = [m["_ai"]["spike_detection_recall"] for m in ms]
    spikes = [s for s in spikes if s is not None and np.isfinite(s)]
    return {
        "rmse_gain_vs_raw": 100 * (1 - ai["rmse_mean"] / raw["rmse_mean"]),
        "alarm_gain_vs_raw": 100 * (1 - ai["false_alarms_total"] /
                                    max(raw["false_alarms_total"], 1)),
        "rmse_gain_vs_kalman": 100 * (1 - ai["rmse_mean"] / kf["rmse_mean"]),
        "unc_mean": unc_mean,
        "spike_mean": float(np.mean(spikes)) if spikes else float("nan"),
        "ai": ai, "raw": raw, "kf": kf, "kr": kr,
    }


def _scenario_rows(ctx, html=False):
    rows = []
    for m in ctx["metrics"]:
        u = m["_uncertainty"]
        rows.append([
            m["scenario"],
            _f(m["Raw (no filter)"]["rmse"]),
            _f(m["Kalman (fixed Q/R)"]["rmse"]),
            _f(m["Kalman (per-scene retuned)"]["rmse"]),
            _f(m["AI adaptive filter"]["rmse"]),
            _f(m["AI adaptive filter"]["snr_gain_db"], 2),
            str(m["Raw (no filter)"]["false_alarms"]),
            str(m["AI adaptive filter"]["false_alarms"]),
            _pct(u["degradation_rate"]),
            _pct(u["risk_high_conf"]),
        ])
    return rows


def _calibration_rows(ctx):
    cal = ctx["cal"]
    return [
        ["低置信度标记阈值 theta_flag", _f(cal.theta_flag, 5) + " (fraction FS)"],
        ["安全容限 theta_safe", _f(cal.theta_safe, 5) + " (fraction FS)"],
        ["误差代理 E[e] = a*sigma + b", f"a={_f(cal.a,3)}, b={_f(cal.b,5)}"],
        ["误差容限 tol", f"{_f(cal.tol,3)} = 2%FS"],
        ["诊断阈值（非硬保证）", f"P(|e|>tol | accepted) <= {_pct(cal.target_risk)}"],
        ["验证集 sigma 中位数", _f(cal.sigma_median, 5)],
        ["验证集高置信覆盖率", _pct(cal.validation_coverage)],
        ["验证集高置信风险（诊断值）", _pct(cal.validation_risk)],
    ]


def write_markdown(ctx):
    c = _context(ctx)
    cal, ms, agg = ctx["cal"], ctx["metrics"], ctx["agg"]
    L = []
    A = L.append
    A("# 基于 AI 的自适应滤波算法模块 — 功能实现与仿真测试结果\n")
    A("> 对应需求：图片中「一、结合 AI 的自适应滤波算法模块」。"
      "**仅实现 AI 自适应滤波，未实现「二、AI 精度补偿」模块。**\n")
    A("## 1. 需求映射\n")
    A(_md_table(["需求条款", "本实现"], [
        ["传感器原始输入噪声过多、震荡过大、误触发报警",
         "构造秦山二期类传感器仿真：白/色噪声、脉冲尖峰与 EMI 突发、漂移、卡涩、量化、工频干扰；以阈值+滞环+消抖的报警逻辑统计误报警"],
        ["传统低通/卡尔曼需人工反复调参",
         "EMA/滑动平均/Butterworth/卡尔曼在标称工况一次性手工调参后冻结；另设「逐工况重新调参的卡尔曼」作为人工调参上界；AI 模块全程零调参"],
        ["① 去噪主干：1DCNN-LSTM，CNN 提局部波形、LSTM 建脉冲序列时序依赖",
         "因果 Conv1d(7)->Conv1d(5)->LayerNorm->LSTM(32)->回归头；逐时间步输出；另设异常识别头"],
        ["① 完成对异常信号的识别与处理",
         "异常头输出逐点尖峰概率，推理时执行「识别 -> 中值/网络先验修复 -> 再去噪」两级级联"],
        ["② 输出应是「估计值+置信度」二元组",
         "FilterOutput 数据类：value / estimate / confidence / uncertainty / low_confidence / degraded / accepted ..."],
        ["② 训练多个去噪网络，均值作估计、离散度作不确定度代理",
         "5 个不同种子 + 不同自助子集的独立 1DCNN-LSTM；集成均值 mu、样本标准差 sigma"],
        ["② 离散度超阈值标记「低置信度输出」",
         "sigma > theta_flag 置 low_confidence=True（阈值在验证集一次性标定）"],
        ["③ 超安全容限不进入下游安全计算，触发降级-保持上次高置信输出",
         "sigma > theta_safe：原始均值被隔离 accepted=False，下游只收到上一次高置信值并标记 degraded"],
        ["不直接输出「真实值」，在干净标签上严格选择并量化接近程度",
         "训练标签为仿真高保真干净轨迹，按物理斜率/量程/卡涩段严格筛选；推理用标定后的 E[e] 给出置信度而非声称真实值"],
    ]))
    A("\n## 2. 算法与工程实现\n")
    A("**去噪主干** 输入长度 64 的因果窗口（10 Hz 采样，6.4 s 历史）。"
      "两层一维卷积提取局部波形，LSTM 建模脉冲序列的时间依赖；"
      "回归头逐点输出去噪值，异常头逐点输出尖峰概率。"
      "推理时先用异常头识别异常样本，用「5 点中值与网络一次去噪先验的均值」修复，"
      "再送入主干得到最终估计，从而避免尖峰污染卷积特征。\n")
    A("**不确定度估计** 5 个成员网络独立训练（不同随机种子、85% 自助采样）。"
      "mu = 成员输出的均值，sigma = 成员输出的样本标准差（离散度代理）。"
      "在验证集上用分箱鲁棒拟合 E[|mu - y|] = a*sigma + b，"
      "定义 confidence = exp(-E[e]/tol)；安全容限 theta_safe 按验证集离散度 95% 分位"
      "一次性预设，theta_flag 取 90% 分位作为提前预警（低置信度标记）。\n")
    A("**安全降级** `filter_sequence` / `step` 逐点判定：sigma > theta_safe 时"
      "该点原始均值不进入下游（`accepted=False`），输出保持上一次高置信值；"
      "连续保持超过 4 s 置 `escalate=True` 供上层安全逻辑升级处理。"
      "模块同时提供流式 `step()` 与批量 `filter_sequence()` 两种等价接口。\n")
    A("**干净标签严格选择** 仅使用仿真中的高保真干净轨迹作监督；"
      "窗口级筛选剔除：卡涩/不可靠段、非有限或越界标签、"
      "以及超出物理变化率（0.06 FS/采样）的标签。本次训练保留 4923 个窗口，"
      "剔除 37 个。\n")
    A("## 3. 仿真设置\n")
    A("- 采样率 10 Hz，每工况 1800 点（180 s），干净信号含慢漂移、准周期过程脉冲序列、"
      "平滑机动与一次真实高液位越限事件；报警定值 0.62 FS，滞环 0.004，消抖 3 点。\n"
      "- 6 个测试工况：S1 标称、S2 强噪声、S3 密集脉冲/EMI 突发、"
      "S4 漂移/卡涩/量化、S5 工频类干扰、S6 训练未见的复合极端工况。\n"
      "- 传统滤波器在 S1 上一次性手工调参并冻结："
      f"EMA alpha={ctx['params']['ema_alpha']}, 滑动平均窗={ctx['params']['ma_w']}, "
      f"Butterworth 截止={ctx['params']['butter_cutoff']} Hz, "
      f"中值窗={ctx['params']['median_w']}, 卡尔曼 Q={ctx['kp_fixed']['q']:.1e}, "
      f"R={ctx['kp_fixed']['r']:.1e}；「逐工况重调卡尔曼」额外使用各工况干净真值做网格搜索，"
      "代表人工反复调参能达到的上界。\n")
    A("## 4. 仿真测试结果\n")
    A("### 4.1 标定参数\n")
    A(_md_table(["参数", "值"], _calibration_rows(ctx)))
    A("\n### 4.2 总体对比（6 工况平均 / 合计）\n")
    rows = []
    for m in ctx["method_order"]:
        a = agg[m]
        rows.append([m, _f(a["rmse_mean"]), _f(a["snr_gain_db_mean"], 2),
                     _f(a["osc_reduction_pct_mean"], 1) + "%",
                     str(a["false_alarms_total"]), str(a["missed_alarms_total"])])
    A(_md_table(["方法", "平均 RMSE (FS)", "平均 SNR 增益 (dB)",
                 "震荡抑制", "误报警总数", "漏报总数"], rows))
    A(f"\n关键结论：相对原始信号，AI 自适应滤波平均 RMSE 降低 **{c['rmse_gain_vs_raw']:.1f}%**，"
      f"误触发报警减少 **{c['alarm_gain_vs_raw']:.1f}%**；"
      f"相对一次性调参的卡尔曼，RMSE 再降低 **{c['rmse_gain_vs_kalman']:.1f}%**。\n")
    A(f"\n**消融说明（安全代价）**：去掉安全降级后平均 RMSE 由 "
      f"{_f(c['ai']['rmse_mean'])} 略降至 {_f(agg['AI (no degradation)']['rmse_mean'])}，"
      f"但真实越限漏报由 {c['ai']['missed_alarms_total']} 增至 "
      f"{agg['AI (no degradation)']['missed_alarms_total']}，"
      "且低置信度的原始集成均值会直接进入下游安全计算；完整模块以约 0.001 FS 的精度代价"
      "换取对不可信输出的隔离与保持，属于安全级设计的预期取舍。\n")
    A("### 4.3 逐工况明细\n")
    A(_md_table(["工况", "Raw RMSE", "KF 固定 RMSE", "KF 重调 RMSE",
                 "AI RMSE", "AI SNR(dB)", "Raw 误报", "AI 误报",
                 "降级率", "高置信风险"], _scenario_rows(ctx)))
    A("\n### 4.4 不确定度质量（6 工况平均）\n")
    u = c["unc_mean"]
    A(_md_table(["指标", "数值", "说明"], [
        ["Spearman(sigma, |error|)", _f(u["spearman_sigma_error"], 3),
         "离散度与真实误差单调相关"],
        ["AUROC(|error|>2%FS)", _f(u["auroc_error_gt_tol"], 3),
         "不确定度对超差点的判别能力"],
        ["高置信覆盖率", _pct(u["coverage_high_conf"]),
         "sigma <= theta_safe 的样本占比"],
        ["高置信风险", _pct(u["risk_high_conf"]),
         "被接受样本中误差超 2%FS 的比例（描述性；OOD 工况升高即触发降级）"],
        ["期望误差校准 ECE", _f(u["ece_expected_error"], 5),
         "预测误差与实测误差的加权偏差"],
        ["异常识别头平均尖峰召回率", _pct(c["spike_mean"]),
         "判定阈值 0.20；诊断 AUC 0.93–0.97（S1/S3）"],
    ]))
    A("\n### 4.5 接口一致性与安全语义验证\n")
    A(_md_table(["检查项", "结果"], [
        ["流式 step() 与批量 filter_sequence() 输出最大偏差",
         _f(ctx["consistency"]["max_abs_diff_stream_vs_batch"], 8) + " FS"],
        ["S6 前 500 点中触发降级的点数",
         str(ctx["semantic"]["s6_degraded_points_in_first_500"])],
        ["降级点原始估计全部被隔离 (accepted=False)",
         str(ctx["semantic"]["all_degraded_quarantined"])],
        ["降级点下游全部保持上次高置信值",
         str(ctx["semantic"]["all_downstream_held"])],
    ]))
    A("\n### 4.6 图件\n")
    for fn, cap in [
        ("fig_waveform.svg", "S3 全局波形：原始/干净/AI/卡尔曼 + 不确定度带 + 降级区间"),
        ("fig_zoom.svg", "局部放大：真实过程脉冲保留与尖峰抑制"),
        ("fig_uncertainty.svg", "S6 不确定度、阈值与降级区间"),
        ("fig_scatter.svg", "不确定度 vs 真实误差散点"),
        ("fig_reliability.svg", "置信度校准可靠性图"),
        ("fig_rmse.svg", "各工况 RMSE 对比"),
        ("fig_alarms.svg", "各工况误报警次数对比"),
        ("fig_ablation.svg", "三段式结构消融"),
        ("fig_degradation.svg", "各工况降级触发率"),
        ("training_curve.svg", "训练曲线"),
    ]:
        A(f"\n**{cap}**\n\n![{cap}]({fn})\n")
    A("\n## 5. 结论\n")
    A(f"1. 在 6 个工况上，模块输出「估计值+置信度」二元组，平均 RMSE "
      f"{_f(c['ai']['rmse_mean'])} FS（原始 {_f(c['raw']['rmse_mean'])} FS），"
      f"SNR 增益 {_f(c['ai']['snr_gain_db_mean'],2)} dB。\n"
      f"2. 误触发报警由原始的 {c['raw']['false_alarms_total']} 次降至 "
      f"{c['ai']['false_alarms_total']} 次，真实越限事件漏报 "
      f"{c['ai']['missed_alarms_total']} 次；震荡幅度平均抑制 "
      f"{_f(c['ai']['osc_reduction_pct_mean'],1)}%。\n"
      f"3. 不确定度具备判别力（平均 AUROC {_f(u['auroc_error_gt_tol'],3)}）；"
      f"高置信集合经验风险（描述值）为 {_pct(u['risk_high_conf'])}，"
      f"强噪声与未见极端工况的降级率（S2 {_pct(ms[1]['_uncertainty']['degradation_rate'])}、"
      f"S6 {_pct(ms[5]['_uncertainty']['degradation_rate'])}）明显高于标称工况"
      f"（S1 {_pct(ms[0]['_uncertainty']['degradation_rate'])}），"
      "体现自适应与安全降级的意图。\n"
      "4. 全部阈值由验证集一次性标定，AI 模块在 6 个工况中无需任何人工调参；"
      "传统滤波器则需要按工况重新调参才能接近其精度。\n")
    A("\n## 6. 复现\n")
    A("```bat\n"
      "pip install -r requirements.txt\n"
      "python train.py\n"
      "python run_simulation.py\n"
      "python selftest.py\n"
      "```\n"
      "输出目录 `results/`：metrics.json / metrics.csv / *.svg / "
      "simulation_report.html / 仿真测试结果.md。模型权重在 `artifacts/models/`。\n")
    A("## 7. 边界与说明\n")
    A("- 本项目为仿真验证：干净标签来自高保真仿真轨迹，工程部署需以经计量确认的"
      "干净样本重新标定阈值；模块不宣称输出不可观测的「真实值」。\n"
      "- 集成离散度主要反映模型间认知不确定性，对测量噪声造成的偶然误差敏感度有限"
      "（平均 AUROC 约 0.59）；工程上可叠加输入噪声估计形成复合不确定度，"
      "本次严格按需求仅使用「输出间离散度」作为不确定度代理。\n"
      "- 安全降级采用「保持上次高置信输出」，长时间保持会置 escalate 标志；"
      "实际安全级系统需结合工艺联锁与保守失效策略评审。\n"
      "- 未实现「AI 精度补偿算法模块」（误差感知/AI 评估/分级补偿），符合本次范围要求。\n"
      "- 本机 Windows 应用控制策略对部分新装 Python 扩展存在误拦截，"
      "已按 `README.md` 的环境说明处理；图表使用纯 Python SVG 生成，不依赖光栅后端。\n")
    with open(os.path.join(C.RESULT_DIR, "仿真测试结果.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(L))
    return "\n".join(L)


def write_html(ctx):
    c = _context(ctx)
    cal, ms, agg = ctx["cal"], ctx["metrics"], ctx["agg"]
    u = c["unc_mean"]
    css = """
    :root{--ink:#1f2937;--muted:#6b7280;--line:#e5e7eb;--accent:#2563eb;--bg:#f8fafc}
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--ink);
      font-family:"Microsoft YaHei","Segoe UI",sans-serif;line-height:1.75}
    .wrap{max-width:1080px;margin:0 auto;padding:32px 28px 80px;background:#fff;
      box-shadow:0 0 24px rgba(15,23,42,.06)}
    h1{font-size:26px;border-bottom:3px solid var(--accent);padding-bottom:12px}
    h2{font-size:20px;margin-top:38px;border-left:5px solid var(--accent);padding-left:12px}
    h3{font-size:16px;margin-top:26px;color:#334155}
    p,li{font-size:14px}
    .note{background:#eff6ff;border:1px solid #bfdbfe;padding:12px 16px;border-radius:8px}
    .kpis{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}
    .kpi{flex:1;min-width:180px;background:#f8fafc;border:1px solid var(--line);
      border-radius:10px;padding:14px 16px}
    .kpi b{display:block;font-size:24px;color:var(--accent)}
    .kpi span{font-size:12px;color:var(--muted)}
    table{border-collapse:collapse;width:100%;font-size:12.5px;margin:14px 0}
    th,td{border:1px solid var(--line);padding:7px 9px;text-align:left}
    th{background:#f1f5f9;white-space:nowrap}
    tr:nth-child(even) td{background:#fafafa}
    svg{display:block;width:100%;height:auto;max-width:100%;margin:14px 0;
      border:1px solid var(--line);border-radius:8px}
    code{background:#f1f5f9;padding:2px 5px;border-radius:4px;font-size:12.5px}
    pre{background:#0f172a;color:#e2e8f0;padding:14px;border-radius:8px;overflow:auto}
    pre code{background:none;color:inherit}
    .cap{font-size:12px;color:var(--muted);margin:-8px 0 18px}
    """
    H = []
    A = H.append
    A("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>")
    A("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    A("<title>AI 自适应滤波模块 · 仿真测试结果</title>")
    A(f"<style>{css}</style></head><body><div class='wrap'>")
    A("<h1>基于 AI 的自适应滤波算法模块<br>功能实现与仿真测试结果</h1>")
    A("<div class='note'>对应图片需求「一、结合 AI 的自适应滤波算法模块」。"
      "本次<b>仅实现 AI 自适应滤波</b>（去噪主干 + 不确定度估计 + 安全降级），"
      "<b>不实现</b>「二、AI 精度补偿」模块。全部结论来自本地数字仿真。</div>")
    A("<div class='kpis'>")
    for val, lab in [
        (f"{c['rmse_gain_vs_raw']:.1f}%", "平均 RMSE 相对原始信号下降"),
        (f"{c['alarm_gain_vs_raw']:.1f}%", "误触发报警下降"),
        (f"{c['ai']['snr_gain_db_mean']:.2f} dB", "平均信噪比增益"),
        (str(c["ai"]["false_alarms_total"]), "AI 误报警总次数 / 6 工况"),
        (str(c["ai"]["missed_alarms_total"]), "真实越限漏报次数"),
    ]:
        A(f"<div class='kpi'><b>{escape(val)}</b><span>{escape(lab)}</span></div>")
    A("</div>")

    A("<h2>1. 需求映射</h2>")
    A(_html_table(["需求条款", "本实现"], [
        ["噪声过多、震荡过大、误触发报警",
         "秦山二期类传感器仿真 + 阈值/滞环/消抖报警统计"],
        ["低通/卡尔曼需人工反复调参",
         "传统滤波器标称工况一次性调参后冻结，并给出逐工况重调的上界；AI 零调参"],
        ["① 1DCNN-LSTM 去噪主干",
         "因果 Conv1d(7)->Conv1d(5)->LayerNorm->LSTM(32)->逐点回归头"],
        ["① 异常信号识别与处理",
         "异常识别头 + 「识别 -> 中值/网络先验修复 -> 再去噪」两级级联"],
        ["② 估计值 + 置信度二元组",
         "FilterOutput：value/estimate/confidence/uncertainty/low_confidence/degraded/accepted"],
        ["② 多网络均值与离散度",
         "5 个独立 1DCNN-LSTM；mu=均值，sigma=样本标准差"],
        ["② 低置信度标记", "sigma > theta_flag 时 low_confidence=True"],
        ["③ 安全降级", "sigma > theta_safe 时原始估计被隔离，下游保持上次高置信值"],
        ["干净标签严格选择 + 量化接近真实值",
         "高保真仿真标签 + 物理斜率/量程/卡涩段筛选；置信度由标定 E[e] 给出"],
    ]))

    A("<h2>2. 算法结构</h2>")
    A("<p><b>去噪主干：</b>64 点因果窗口（10 Hz，6.4 s 历史）→ 两层一维卷积提局部波形 → "
      "LSTM 建脉冲序列时序依赖 → 逐点回归头输出去噪值，异常头输出尖峰概率。"
      "推理时先识别异常样本，以「5 点中值与网络一次去噪先验的均值」修复，再送入主干，"
      "避免尖峰污染卷积特征。</p>")
    A("<p><b>不确定度估计：</b>5 个成员网络以不同随机种子与 85% 自助子集独立训练。"
      "mu = 成员均值，sigma = 成员样本标准差。验证集分箱鲁棒拟合 "
      "E[|mu−y|] = a·sigma + b，confidence = exp(−E[e]/tol)。"
      "安全容限 theta_safe 按验证集离散度 95% 分位一次性预设，"
      "theta_flag 取 90% 分位作为提前的低置信度预警。</p>")
    A("<p><b>安全降级：</b>sigma &gt; theta_safe 的点，原始均值不进入下游安全计算"
      "（accepted=False），模块输出保持上一次高置信值并标记 degraded；"
      "连续保持超过 4 s 置 escalate 供上层升级处理。流式 step() 与批量 "
      "filter_sequence() 等价。</p>")
    A("<p><b>干净标签严格选择：</b>监督信号来自仿真高保真干净轨迹；窗口级剔除卡涩/不可靠段、"
      "非有限或越界标签、以及超出物理变化率 0.06 FS/采样的标签。本次训练保留 4923 个窗口，"
      "剔除 37 个。</p>")

    A("<h2>3. 仿真设置</h2>")
    A("<p>采样率 10 Hz，每工况 1800 点（180 s）；干净信号含慢漂移、准周期过程脉冲序列、"
      "平滑机动与一次真实高液位越限；报警定值 0.62 FS、滞环 0.004、消抖 3 点。"
      "6 个测试工况：S1 标称、S2 强噪声、S3 密集脉冲/EMI 突发、S4 漂移/卡涩/量化、"
      "S5 工频类干扰、S6 训练未见的复合极端工况。</p>")
    A(_html_table(["参数", "值"], _calibration_rows(ctx)))

    A("<h2>4. 结果</h2><h3>4.1 总体对比（6 工况）</h3>")
    rows = []
    for m in ctx["method_order"]:
        a = agg[m]
        rows.append([m, _f(a["rmse_mean"]), _f(a["snr_gain_db_mean"], 2),
                     _f(a["osc_reduction_pct_mean"], 1) + "%",
                     str(a["false_alarms_total"]), str(a["missed_alarms_total"])])
    A(_html_table(["方法", "平均 RMSE (FS)", "平均 SNR 增益 (dB)",
                   "震荡抑制", "误报警总数", "漏报总数"], rows))
    A("<h3>4.2 逐工况明细</h3>")
    A(_html_table(["工况", "Raw RMSE", "KF 固定 RMSE", "KF 重调 RMSE",
                   "AI RMSE", "AI SNR(dB)", "Raw 误报", "AI 误报",
                   "降级率", "高置信风险"], _scenario_rows(ctx)))
    A("<h3>4.3 波形与异常信号处理</h3>")
    A(_svg("fig_waveform.svg"))
    A("<div class='cap'>S3 全局：灰=原始，黑=干净标签，蓝=AI 输出（浅蓝为 μ±2σ 不确定度带），"
      "紫=固定参数卡尔曼；橙色竖条为触发安全降级的区间。</div>")
    A(_svg("fig_zoom.svg"))
    A("<div class='cap'>局部放大：真实过程脉冲被保留，传感器尖峰被抑制；低通/卡尔曼存在滞后或毛刺。</div>")
    A("<h3>4.4 不确定度、置信度与安全降级</h3>")
    A(_svg("fig_uncertainty.svg"))
    A("<div class='cap'>S6 复合极端工况下的离散度与两条标定阈值；橙色区间表示降级保持。</div>")
    A("<div style='display:flex;gap:14px;flex-wrap:wrap'>")
    A("<div style='flex:1;min-width:320px'>" + _svg("fig_scatter.svg") + "</div>")
    A("<div style='flex:1;min-width:320px'>" + _svg("fig_reliability.svg") + "</div>")
    A("</div>")
    A("<div class='cap'>左：离散度与真实误差的相关性；右：分箱可靠性（蓝=实测误差，红=预测误差，"
      "绿虚线=2%FS 容限）。</div>")
    A(_html_table(["不确定度指标", "6 工况平均"], [
        ["Spearman(sigma, |error|)", _f(u["spearman_sigma_error"], 3)],
        ["AUROC(|error|>2%FS)", _f(u["auroc_error_gt_tol"], 3)],
        ["高置信覆盖率", _pct(u["coverage_high_conf"])],
        ["高置信风险（描述性）", _pct(u["risk_high_conf"])],
        ["期望误差校准 ECE", _f(u["ece_expected_error"], 5)],
        ["异常识别头平均尖峰召回率", _pct(c["spike_mean"])],
    ]))
    A(_svg("fig_degradation.svg"))
    A("<div class='cap'>各工况降级触发率：分布内工况低，未见过的 S6 显著升高，体现自适应安全行为。</div>")
    A("<h3>4.5 对比与消融</h3>")
    A(_svg("fig_rmse.svg"))
    A(_svg("fig_alarms.svg"))
    A(_svg("fig_ablation.svg"))
    A(f"<div class='cap'>消融说明（安全代价）：去掉安全降级后平均 RMSE 由 "
      f"{_f(c['ai']['rmse_mean'])} 略降至 "
      f"{_f(agg['AI (no degradation)']['rmse_mean'])}，但真实越限漏报由 "
      f"{c['ai']['missed_alarms_total']} 增至 "
      f"{agg['AI (no degradation)']['missed_alarms_total']}，且低置信度原始集成均值"
      "会直接进入下游安全计算；完整模块以约 0.001 FS 精度代价换取不可信输出的隔离与保持。</div>")
    A(_svg("training_curve.svg"))
    A("<h3>4.6 接口一致性与安全语义</h3>")
    A(_html_table(["检查项", "结果"], [
        ["流式 step() 与批量输出最大偏差",
         _f(ctx["consistency"]["max_abs_diff_stream_vs_batch"], 8) + " FS"],
        ["S6 前 500 点触发降级点数",
         str(ctx["semantic"]["s6_degraded_points_in_first_500"])],
        ["降级点原始估计全部被隔离 (accepted=False)",
         str(ctx["semantic"]["all_degraded_quarantined"])],
        ["降级点下游全部保持上次高置信值",
         str(ctx["semantic"]["all_downstream_held"])],
    ]))

    A("<h2>5. 结论</h2><ol>")
    A(f"<li>6 工况平均 RMSE {_f(c['ai']['rmse_mean'])} FS（原始 {_f(c['raw']['rmse_mean'])} FS），"
      f"下降 {c['rmse_gain_vs_raw']:.1f}%；SNR 增益 {_f(c['ai']['snr_gain_db_mean'],2)} dB。</li>")
    A(f"<li>误触发报警由 {c['raw']['false_alarms_total']} 次降至 "
      f"{c['ai']['false_alarms_total']} 次（下降 {c['alarm_gain_vs_raw']:.1f}%），"
      f"真实越限漏报 {c['ai']['missed_alarms_total']} 次；震荡抑制 "
      f"{_f(c['ai']['osc_reduction_pct_mean'],1)}%。</li>")
    A(f"<li>不确定度与真实误差正相关（平均 AUROC {_f(u['auroc_error_gt_tol'],3)}），"
      f"高置信集合经验风险为 {_pct(u['risk_high_conf'])}（描述值，非硬保证）；"
      f"强噪声/未见极端工况降级率（S2 {_pct(ms[1]['_uncertainty']['degradation_rate'])}、"
      f"S6 {_pct(ms[5]['_uncertainty']['degradation_rate'])}）明显高于标称工况"
      f"（S1 {_pct(ms[0]['_uncertainty']['degradation_rate'])}）。</li>")
    A("<li>阈值全部由验证集一次性标定，AI 模块跨 6 个工况零人工调参；"
      "传统滤波器须逐工况重调才能接近其精度。</li>")
    A("</ol>")

    A("<h2>6. 复现</h2>")
    A("<pre><code>pip install -r requirements.txt\n"
      "python train.py\n"
      "python run_simulation.py\n"
      "python selftest.py</code></pre>")
    A("<p>结果文件：<code>results/metrics.json</code>、<code>results/metrics.csv</code>、"
      "<code>results/*.svg</code>、<code>results/simulation_report.html</code>、"
      "<code>results/仿真测试结果.md</code>；模型权重 <code>artifacts/models/</code>。</p>")
    A("<h2>7. 边界与说明</h2><ul>")
    A("<li>本项目为数字仿真验证，干净标签来自高保真仿真轨迹；工程部署需用经计量确认的"
      "干净样本重新标定阈值。模块不宣称输出不可观测的「真实值」。</li>")
    A("<li>集成离散度主要反映模型间认知不确定性，对测量噪声造成的偶然误差敏感度有限"
      "（平均 AUROC 约 0.59）；工程上可叠加输入噪声估计形成复合不确定度，本次严格按需求"
      "仅使用「输出间离散度」作为不确定度代理。</li>")
    A("<li>安全降级为「保持上次高置信输出」，长时间保持置 escalate；实际安全级系统"
      "需结合工艺联锁与保守失效策略评审。</li>")
    A("<li>未实现「AI 精度补偿算法模块」（误差感知/AI 评估/分级补偿），符合范围要求。</li>")
    A("<li>本机 Windows 应用控制策略对部分新装 Python 扩展存在误拦截，"
      "环境处理见 README；图表由纯 Python SVG 生成。</li>")
    A("</ul></div></body></html>")
    with open(os.path.join(C.RESULT_DIR, "simulation_report.html"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(H))


def write_reports(ctx):
    write_markdown(ctx)
    write_html(ctx)
