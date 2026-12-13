# -*- coding: utf-8 -*-
"""汇总各步骤产物，输出一张指标总表并写入 out/summary.md。"""
import json
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


def j(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


rows = []

calib = os.path.join(OUT, "calib.npz")
if os.path.exists(calib):
    z = np.load(calib)
    rows.append(("1 标定", "重投影 RMS", f"{float(z['rms']):.3f} px", "<= 1.0（参考 1.185）"))
    rows.append(("1 标定", "焦距 fx / fy", f"{z['K'][0, 0]:.1f} / {z['K'][1, 1]:.1f}", "两者接近"))

m = j("mask_stats.json")
if m:
    vals = [v["ratio"] for v in m.values()]
    rows.append(("2 阈值", "掩膜占比范围", f"{min(vals):.2%} ~ {max(vals):.2%}", "0.3% ~ 20%"))

w = j("warp_check.json")
if w:
    rows.append(("3 透视", "车道线倾角", f"{w['angle_deg']:.2f}°", "<= 3°"))
    rows.append(("3 透视", "四点回代误差", f"{w['corner_err_px']:.6f} px", "<= 0.5"))

f = j("fit_stats.json")
if f:
    rows.append(("4 拟合", "残差中位数（左/右）",
                 f"{f['residual_left_median']:.2f} / {f['residual_right_median']:.2f} px", "<= 25 px"))

c = j("curvature.json")
if c:
    rows.append(("5 物理量", "直道半径", f"{c['straight_R_m']:.0f} m", "> 800"))
    rows.append(("5 物理量", "弯道半径", f"{c['curve_R_m']:.0f} m", "150 ~ 1200"))
    rows.append(("5 物理量", "横向偏移", f"{c['offset_m']:+.2f} m", "|x| < 1.5"))

p = j("perf.json")
if p:
    rows.append(("6 视频", "单帧耗时", f"{p['ms_per_frame']:.1f} ms（{p['fps']:.1f} fps）", "<= 130 ms"))
    rows.append(("6 视频", "处理帧数", f"{p['frames']} 帧", ">= 100"))

q = j("compare_fast_slow.json")
if q and "fast_vs_slow_mean_px" in q:
    rows.append(("对比", "快慢两路径曲线差",
                 f"{q['fast_vs_slow_mean_px']:.2f} px（p95 {q['fast_vs_slow_p95_px']:.2f}）", "越小越一致"))

widths = (10, 22, 32)
print("=" * 78)
print(f"{'步骤':<{widths[0]}}{'指标':<{widths[1]}}{'我的结果':<{widths[2]}}参考")
print("=" * 78)
for a, b, c_, d in rows:
    print(f"{a:<{widths[0]}}{b:<{widths[1]}}{c_:<{widths[2]}}{d}")
print("=" * 78)

md = ["| 步骤 | 指标 | 我的结果 | 参考 |", "| --- | --- | --- | --- |"]
md += [f"| {a} | {b} | {c_} | {d} |" for a, b, c_, d in rows]
with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(md) + "\n")
print("已保存 out/summary.md")
sys.exit(0)
