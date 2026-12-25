"""End-to-end simulation test of the AI adaptive filtering module.

Usage:  python run_simulation.py     (requires `python train.py` first)

Produces results/metrics.json, metrics.csv, SVG figures, Markdown + HTML report.
"""
import csv
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aifilter import config as C
from aifilter.simulator import NoiseSpec, simulate
from aifilter.ensemble import DeepEnsemble
from aifilter.filter_module import AIAdaptiveFilter
from aifilter.baselines import (apply_all, tune_simple, tune_kalman, kalman_cv)
from aifilter.metrics import evaluate_scenario
from aifilter.svgplot import (line_chart, bar_chart, scatter_chart,
                              reliability_chart)
from aifilter import report as R

SCENARIO_DEFS = [
    ("S1 标称工况", NoiseSpec(sigma=0.030, colored=0.010, spike_p=0.010,
                          bursts=2, label="nominal")),
    ("S2 强噪声", NoiseSpec(sigma=0.090, colored=0.040, spike_p=0.020,
                         bursts=3, drift=0.020, hetero=0.6, label="heavy noise")),
    ("S3 密集脉冲/EMI 突发", NoiseSpec(sigma=0.040, spike_p=0.050, bursts=8,
                                 burst_len=(8, 25), label="impulse bursts")),
    ("S4 漂移/卡涩/量化", NoiseSpec(sigma=0.050, drift=0.040, bias=0.060,
                              dropouts=4, quant=0.020, label="drift+stuck")),
    ("S5 工频类干扰", NoiseSpec(sigma=0.030, emi=0.060, spike_p=0.010,
                          label="line interference")),
    ("S6 未见过的复合极端工况", NoiseSpec(sigma=0.130, colored=0.060,
                                  spike_p=0.060, bursts=10, drift=0.050,
                                  emi=0.050, quant=0.030, dropouts=3,
                                  label="OOD stress")),
]

METHOD_ORDER = [
    "Raw (no filter)", "Moving average", "EMA low-pass", "Butterworth LPF",
    "Kalman (fixed Q/R)", "Median filter", "Kalman (per-scene retuned)",
    "AI (single network)", "AI (no anomaly repair)", "AI (no degradation)",
    "AI adaptive filter",
]

COL = {
    "Raw (no filter)": "#9ca3af",
    "Moving average": "#a3a3a3",
    "EMA low-pass": "#f59e0b",
    "Butterworth LPF": "#84cc16",
    "Kalman (fixed Q/R)": "#8b5cf6",
    "Median filter": "#14b8a6",
    "Kalman (per-scene retuned)": "#ec4899",
    "AI (single network)": "#60a5fa",
    "AI (no anomaly repair)": "#38bdf8",
    "AI (no degradation)": "#f472b6",
    "AI adaptive filter": "#2563eb",
}


def contiguous_bands(mask, t):
    idx = np.flatnonzero(mask)
    out = []
    if len(idx):
        s = p = idx[0]
        for k in idx[1:]:
            if k > p + 1:
                out.append((t[s], t[p] + 1.0 / C.FS))
                s = k
            p = k
        out.append((t[s], t[p] + 1.0 / C.FS))
    return [{"x0": a, "x1": b, "color": "#f59e0b", "opacity": 0.16}
            for a, b in out]


def pooled_reliability(sigmas, errors, cal, nb=12):
    s = np.concatenate(sigmas)
    e = np.concatenate(errors)
    order = np.argsort(s)
    bins = np.array_split(order, nb)
    out = []
    for b in bins:
        sb, eb = s[b], e[b]
        pred = cal.a * sb + cal.b
        out.append({"sigma": float(np.median(sb)),
                    "observed_err": float(np.mean(eb)),
                    "predicted_err": float(np.mean(pred))})
    return out, s, e


def write_svg(name, svg):
    with open(os.path.join(C.RESULT_DIR, name), "w", encoding="utf-8") as f:
        f.write(svg)


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)) and not np.isfinite(float(o)):
        return None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    np.random.seed(20261108)
    print("[1/5] loading trained ensemble + calibration ...", flush=True)
    filt = AIAdaptiveFilter.from_artifacts()
    cal = filt.cal
    models = filt.ensemble.models
    f_norepair = AIAdaptiveFilter(DeepEnsemble(models), cal,
                                  use_anomaly_repair=False)
    f_single = AIAdaptiveFilter(DeepEnsemble([models[0]]), cal,
                                bypass_degradation=True)

    print("[2/5] generating 6 test scenes ...", flush=True)
    scenes = []
    for i, (name, spec) in enumerate(SCENARIO_DEFS):
        scenes.append((name, spec, simulate(1800, seed=21000 + i,
                                            clean_seed=31000 + i, spec=spec)))

    # manual one-time tuning of conventional filters on the nominal scene
    params = tune_simple(scenes[0][2].raw, scenes[0][2].clean)
    kp_fixed = tune_kalman(scenes[0][2].raw, scenes[0][2].clean)
    print(f"    tuned on S1: {params}, Kalman Q/R={kp_fixed}", flush=True)

    print("[3/5] filtering + evaluating ...", flush=True)
    all_metrics, ai_by_name, others_by_name, kp_by_name = [], {}, {}, {}
    for name, spec, res in scenes:
        ai = filt.filter_sequence(res.raw)
        kp2 = tune_kalman(res.raw, res.clean)   # oracle manual retuning
        others = apply_all(res.raw, params, kp_fixed)
        others["Kalman (per-scene retuned)"] = kalman_cv(res.raw, kp2["q"], kp2["r"])
        others["AI (single network)"] = f_single.filter_sequence(res.raw)["value"]
        others["AI (no anomaly repair)"] = f_norepair.filter_sequence(res.raw)["value"]
        m = evaluate_scenario(name, res, ai, others, cal, C.WARMUP)
        all_metrics.append(m)
        ai_by_name[name] = ai
        others_by_name[name] = others
        kp_by_name[name] = kp2
        print(f"    {name}: AI rmse={m['AI adaptive filter']['rmse']:.4f} "
              f"false_alarms={m['AI adaptive filter']['false_alarms']} "
              f"raw_false_alarms={m['Raw (no filter)']['false_alarms']} "
              f"degrade={m['_uncertainty']['degradation_rate']:.1%}", flush=True)

    # aggregate
    agg = {}
    for method in METHOD_ORDER:
        agg[method] = {
            "rmse_mean": float(np.mean([m[method]["rmse"] for m in all_metrics])),
            "mae_mean": float(np.mean([m[method]["mae"] for m in all_metrics])),
            "snr_gain_db_mean": float(np.mean([m[method]["snr_gain_db"] for m in all_metrics])),
            "osc_reduction_pct_mean": float(np.mean([m[method]["oscillation_reduction_pct"] for m in all_metrics])),
            "false_alarms_total": int(sum(m[method]["false_alarms"] for m in all_metrics)),
            "missed_alarms_total": int(sum(m[method]["missed_alarms"] for m in all_metrics)),
        }

    # ---------------------------------------------------------- consistency ----
    print("[4/5] streaming/ offline consistency + safety-degradation semantics ...",
          flush=True)
    name3, spec3, res3 = scenes[2]
    name6, spec6, res6 = scenes[5]
    f_stream = AIAdaptiveFilter(filt.ensemble, cal)
    f_stream.reset()
    stream_out = [f_stream.step(float(x)) for x in res3.raw[:320]]
    stream_vals = np.array([o.value for o in stream_out])
    consistency = {
        "max_abs_diff_stream_vs_batch": float(np.max(
            np.abs(stream_vals - ai_by_name[name3]["value"][:320]))),
        "n_samples": 320,
    }
    f_stream2 = AIAdaptiveFilter(filt.ensemble, cal)
    f_stream2.reset()
    deg_outputs = []
    for x in res6.raw[:500]:
        o = f_stream2.step(float(x))
        if o.degraded:
            deg_outputs.append(o)
    semantic = {
        "s6_degraded_points_in_first_500": len(deg_outputs),
        "all_degraded_quarantined": bool(all(not o.accepted for o in deg_outputs)),
        "all_downstream_held": bool(all(
            f_stream2.downstream_safety_calc(o)[1] == "held_last_high_confidence"
            for o in deg_outputs)),
        "example": asdict(deg_outputs[0]) if deg_outputs else None,
    }
    print(f"    stream-vs-batch max diff = "
          f"{consistency['max_abs_diff_stream_vs_batch']:.2e}", flush=True)
    print(f"    degraded points quarantined = {semantic['all_degraded_quarantined']}, "
          f"downstream held = {semantic['all_downstream_held']}", flush=True)

    # --------------------------------------------------------------- charts ----
    print("[5/5] generating SVG figures + reports ...", flush=True)
    t = np.arange(len(res3.raw)) / C.FS
    ai3 = ai_by_name[name3]
    o3 = others_by_name[name3]
    band3 = contiguous_bands(~ai3["accepted"], t)
    common = dict(xlim=(0, float(t[-1])), ylim=(0.15, 0.85),
                  xlabel="time / s", ylabel="sensor value (fraction FS)",
                  xticks=np.linspace(0, t[-1], 7),
                  yticks=np.linspace(0.15, 0.85, 6), w=980, h=360, stride=2)
    wave_series = [
        {"x": t, "y": res3.raw, "color": "#cbd5e1", "label": "raw sensor",
         "width": 1.0, "opacity": 0.9},
        {"x": t, "y": res3.clean, "color": "#111827",
         "label": "clean reference (label)", "width": 2.0},
        {"x": t, "y": ai3["estimate"] + 2 * ai3["uncertainty"],
         "fill": ai3["estimate"] - 2 * ai3["uncertainty"],
         "color": "#2563eb", "width": 0, "fill_opacity": 0.16},
        {"x": t, "y": ai3["value"], "color": COL["AI adaptive filter"],
         "label": "AI adaptive filter", "width": 2.1},
        {"x": t, "y": o3["Kalman (fixed Q/R)"],
         "color": COL["Kalman (fixed Q/R)"], "label": "Kalman (fixed Q/R)",
         "width": 1.4},
    ]
    write_svg("fig_waveform.svg", line_chart(
        wave_series, title="S3 密集脉冲/EMI 突发：滤波效果与不确定度带",
        bands=band3,
        hlines=[{"y": C.ALARM_THRESHOLD, "color": "#dc2626",
                 "label": "alarm setpoint"}], **common))
    # zoom
    k0, k1 = int(30 * C.FS), int(55 * C.FS)
    sl = slice(k0, k1)
    zt = t[sl]
    zseries = [
        {"x": zt, "y": res3.raw[sl], "color": "#cbd5e1", "label": "raw sensor",
         "width": 1.1},
        {"x": zt, "y": res3.clean[sl], "color": "#111827",
         "label": "clean reference", "width": 2.2},
        {"x": zt, "y": ai3["value"][sl], "color": COL["AI adaptive filter"],
         "label": "AI adaptive filter", "width": 2.3},
        {"x": zt, "y": o3["EMA low-pass"][sl], "color": COL["EMA low-pass"],
         "label": "EMA low-pass", "width": 1.5},
        {"x": zt, "y": o3["Kalman (fixed Q/R)"][sl],
         "color": COL["Kalman (fixed Q/R)"], "label": "Kalman (fixed Q/R)",
         "width": 1.5},
    ]
    write_svg("fig_zoom.svg", line_chart(
        zseries, xlim=(30, 55), ylim=(0.25, 0.78),
        xlabel="time / s", ylabel="sensor value (fraction FS)",
        title="局部放大：真实过程脉冲保留 vs 传感器尖峰抑制",
        xticks=np.linspace(30, 55, 6), yticks=np.linspace(0.25, 0.78, 6),
        bands=contiguous_bands((~ai3["accepted"])[sl], zt), w=980, h=340,
        stride=1))

    # uncertainty / degradation timeline (OOD scene)
    ai6 = ai_by_name[name6]
    t6 = np.arange(len(res6.raw)) / C.FS
    write_svg("fig_uncertainty.svg", line_chart(
        [{"x": t6, "y": ai6["uncertainty"], "color": "#2563eb",
          "label": "ensemble dispersion sigma", "width": 1.6}],
        xlim=(0, float(t6[-1])),
        ylim=(0, float(np.quantile(ai6["uncertainty"], 0.995)) * 1.15),
        xlabel="time / s", ylabel="uncertainty (fraction FS)",
        title="S6 复合极端工况：不确定度、安全容限与降级区间",
        xticks=np.linspace(0, t6[-1], 7),
        bands=contiguous_bands(~ai6["accepted"], t6),
        hlines=[{"y": cal.theta_safe, "color": "#dc2626",
                 "label": f"theta_safe={cal.theta_safe:.4f}"},
                {"y": cal.theta_flag, "color": "#f59e0b",
                 "label": f"theta_flag={cal.theta_flag:.4f}"}],
        w=980, h=320, stride=2))

    # pooled uncertainty quality
    sig_all, err_all = [], []
    for name, spec, res in scenes:
        ai = ai_by_name[name]
        k = C.WARMUP
        sig_all.append(ai["uncertainty"][k:])
        err_all.append(np.abs(ai["estimate"][k:] - res.clean[k:]))
    bins, s_all, e_all = pooled_reliability(sig_all, err_all, cal, 12)
    write_svg("fig_reliability.svg", reliability_chart(bins, cal))
    keep = np.linspace(0, len(s_all) - 1, 3500).astype(int)
    trend_x = [b["sigma"] for b in bins]
    trend_y = [b["observed_err"] for b in bins]
    write_svg("fig_scatter.svg", scatter_chart(
        s_all[keep], e_all[keep],
        (0, float(np.quantile(s_all, 0.995)) * 1.05),
        (0, float(np.quantile(e_all, 0.995)) * 1.05),
        xlabel="ensemble dispersion sigma (fraction FS)",
        ylabel="|estimate - clean| (fraction FS)",
        title="不确定度与真实误差的相关性（全部 6 个工况）",
        trend=(trend_x, trend_y), w=600, h=360))

    # RMSE / false-alarm bar charts
    short_labels = [n.split(" ")[0] for n, _, _ in scenes]
    rmse_groups = [
        {"name": m, "color": COL[m],
         "values": [x[m]["rmse"] for x in all_metrics]}
        for m in ["Raw (no filter)", "EMA low-pass", "Kalman (fixed Q/R)",
                  "Kalman (per-scene retuned)", "AI adaptive filter"]]
    write_svg("fig_rmse.svg", bar_chart(
        short_labels, rmse_groups, ylabel="RMSE (fraction FS)",
        title="各工况滤波精度对比（越低越好）", w=980, h=360))
    alarm_groups = [
        {"name": m, "color": COL[m],
         "values": [x[m]["false_alarms"] for x in all_metrics]}
        for m in ["Raw (no filter)", "EMA low-pass", "Kalman (fixed Q/R)",
                  "AI adaptive filter"]]
    write_svg("fig_alarms.svg", bar_chart(
        short_labels, alarm_groups, ylabel="false alarm events",
        title="误触发报警次数对比（越低越好）", w=980, h=360,
        value_fmt="{:.0f}"))
    abl_groups = [
        {"name": "mean RMSE", "color": "#2563eb",
         "values": [agg[m]["rmse_mean"] for m in
                    ["AI adaptive filter", "AI (no degradation)",
                     "AI (no anomaly repair)", "AI (single network)"]]},
    ]
    write_svg("fig_ablation.svg", bar_chart(
        ["完整模块", "去掉安全降级", "去掉异常识别修复", "单网络(无集成)"],
        abl_groups, ylabel="mean RMSE (fraction FS)",
        title="消融对比：精度与安全隔离的取舍", w=760, h=320))
    write_svg("fig_degradation.svg", bar_chart(
        short_labels,
        [{"name": "degradation rate", "color": "#f59e0b",
          "values": [m["_uncertainty"]["degradation_rate"] for m in all_metrics]}],
        ylabel="fraction of samples held", title="安全降级触发率（自适应行为）",
        w=760, h=300, ylim=(0, 1.0)))

    # ---------------------------------------------------------- data files ----
    with open(os.path.join(C.RESULT_DIR, "metrics.json"), "w",
              encoding="utf-8") as f:
        payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "calibration": asdict(cal),
            "baseline_params": {"simple": params, "kalman_fixed": kp_fixed,
                                "kalman_per_scene": kp_by_name},
            "scenarios": [{"name": n, "noise": asdict(s)} for n, s, _ in scenes],
            "per_scenario": all_metrics,
            "aggregate": agg,
            "streaming_consistency": consistency,
            "degradation_semantics": semantic,
            "elapsed_s": round(time.time() - t0, 1),
        }
        json.dump(_json_safe(payload), f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(C.RESULT_DIR, "metrics.csv")
    fields = ["scenario", "method", "rmse", "mae", "max_abs_err",
              "snr_gain_db", "oscillation", "oscillation_reduction_pct",
              "false_alarms", "true_alarms_found", "missed_alarms",
              "alarm_on_ratio"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for m in all_metrics:
            for method in METHOD_ORDER:
                row = {"scenario": m["scenario"], "method": method}
                row.update({k: round(float(m[method][k]), 6)
                            for k in fields if k not in ("scenario", "method")})
                wr.writerow(row)

    ctx = {
        "scenes": scenes, "metrics": all_metrics, "agg": agg, "cal": cal,
        "params": params, "kp_fixed": kp_fixed, "kp_by_name": kp_by_name,
        "consistency": consistency, "semantic": semantic,
        "bins": bins, "method_order": METHOD_ORDER,
        "elapsed": round(time.time() - t0, 1),
        "train_summary": json.load(open(os.path.join(C.ARTIFACT_DIR,
                                                     "train_summary.json"),
                                        encoding="utf-8")),
    }
    R.write_reports(ctx)
    print(f"done in {ctx['elapsed']} s; results -> {C.RESULT_DIR}", flush=True)
    print("\n=== aggregate ===", flush=True)
    for m in ["Raw (no filter)", "Kalman (fixed Q/R)",
              "Kalman (per-scene retuned)", "AI adaptive filter"]:
        a = agg[m]
        print(f"  {m:32s} rmse={a['rmse_mean']:.4f} "
              f"snr={a['snr_gain_db_mean']:.2f}dB "
              f"false_alarms={a['false_alarms_total']} "
              f"missed={a['missed_alarms_total']}", flush=True)


if __name__ == "__main__":
    main()
