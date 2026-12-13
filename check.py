# -*- coding: utf-8 -*-
"""每一步的自动判分。规则写死在下面，你只管把产物做出来。

用法：
    python check.py --step 1
    python check.py --all
    python check.py --step 3 --verbose

只读 out/ 下的产物，不碰你的源码——所以你写成什么样都行，结果对就行。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

PASS, FAIL = "PASS", "FAIL"


def p(path):
    return os.path.join(OUT, path)


def need_file(name, min_kb=1):
    full = p(name)
    if not os.path.exists(full):
        return False, f"缺少 out/{name}"
    if name.lower().endswith(".png"):
        # PNG 大多能压得很小（黑底白线的图只有几十 KB），所以看尺寸而不是体积
        try:
            import struct
            with open(full, "rb") as f:
                head = f.read(24)
            if head[:8] != b"\x89PNG\r\n\x1a\n":
                return False, f"out/{name} 不是合法 PNG"
            w, h = struct.unpack(">II", head[16:24])
        except Exception as e:  # noqa: BLE001
            return False, f"out/{name} 读不出来：{e}"
        if w < 640 or h < 360:
            return False, f"out/{name} 只有 {w}x{h}，太小"
        return True, f"out/{name} 存在（{w}x{h}，{os.path.getsize(full) / 1024:.0f} KB）"
    kb = os.path.getsize(full) / 1024
    if kb < min_kb:
        return False, f"out/{name} 只有 {kb:.1f} KB，太小，可能没写成功"
    return True, f"out/{name} 存在（{kb:.0f} KB）"


def need_json(name):
    full = p(name)
    if not os.path.exists(full):
        return None, f"缺少 out/{name}"
    try:
        with open(full, encoding="utf-8") as f:
            return json.load(f), None
    except Exception as e:  # noqa: BLE001
        return None, f"out/{name} 不是合法 JSON：{e}"


def need_npz(name, keys):
    full = p(name)
    if not os.path.exists(full):
        return None, f"缺少 out/{name}"
    import numpy as np
    try:
        z = np.load(full)
    except Exception as e:  # noqa: BLE001
        return None, f"out/{name} 读不出来：{e}"
    missing = [k for k in keys if k not in z]
    if missing:
        return None, f"out/{name} 缺少键：{missing}（有的键：{list(z.keys())}）"
    return z, None


def step1():
    msgs, ok_all = [], True
    z, err = need_npz("calib.npz", ["K", "dist", "rms"])
    if err:
        return False, [err + "　→ 用 np.savez('out/calib.npz', K=K, dist=dist, rms=rms) 保存"]
    import numpy as np
    K, dist, rms = z["K"], z["dist"], float(z["rms"])
    checks = [
        (K.shape == (3, 3), f"K 形状 {K.shape}（应为 (3,3)）"),
        (500 <= K[0, 0] <= 2500, f"fx={K[0, 0]:.1f}（正常范围 500~2500）"),
        (0.8 <= K[0, 0] / max(K[1, 1], 1e-9) <= 1.25, f"fx/fy={K[0, 0] / K[1, 1]:.2f}（应接近 1）"),
        (dist.size in (4, 5, 8), f"dist 元素 {dist.size} 个（正常 4/5/8 个：k1 k2 p1 p2 k3）"),
        (rms <= 1.0, f"重投影 RMS={rms:.3f} px（要求 ≤ 1.0；参考实现无亚像素时 1.185）"),
    ]
    for good, msg in checks:
        msgs.append(("OK " if good else "✗ ") + msg)
        ok_all &= good
    f1, m1 = need_file("undistort_compare.png", 30)
    msgs.append(m1)
    ok_all &= f1
    return ok_all, msgs


def step2():
    msgs, ok_all = [], True
    f, m = need_file("thresh_panels.png", 50)
    msgs.append(m)
    ok_all &= f
    d, err = need_json("mask_stats.json")
    if err:
        return False, msgs + [err + "　→ 记录每张图掩膜非零像素占比，例如 {\"test2.jpg\": {\"ratio\": 0.03}}"]
    if len(d) < 4:
        msgs.append(f"✗ 只统计了 {len(d)} 张图，要求 ≥ 4 张")
        ok_all = False
    for name, item in d.items():
        r = float(item.get("ratio", -1))
        good = 0.003 <= r <= 0.2
        msgs.append(("OK " if good else "✗ ") + f"{name}: 掩膜占比 {r:.2%}（合理区间 0.3%~20%）")
        ok_all &= good
    return ok_all, msgs


def step3():
    msgs, ok_all = [], True
    f, m = need_file("warp_compare.png", 50)
    msgs.append(m)
    ok_all &= f
    d, err = need_json("warp_check.json")
    if err:
        return False, msgs + [err + "　→ 记录 {\"angle_deg\": 车道线与竖直夹角, \"corner_err_px\": 四点回代误差}"]
    ang = abs(float(d.get("angle_deg", 999)))
    cerr = abs(float(d.get("corner_err_px", 999)))
    g1 = ang <= 3.0
    msgs.append(("OK " if g1 else "✗ ") + f"鸟瞰图中车道线与竖直方向夹角 {ang:.2f}°（要求 ≤ 3°）")
    g2 = cerr <= 0.5
    msgs.append(("OK " if g2 else "✗ ") + f"四点回代误差 {cerr:.3f} px（要求 ≤ 0.5，矩阵写对时接近 0）")
    ok_all &= g1 and g2
    return ok_all, msgs


def step4():
    msgs, ok_all = [], True
    f, m = need_file("fit_test2.png", 50)
    msgs.append(m)
    ok_all &= f
    d, err = need_json("fit_stats.json")
    if err:
        return False, msgs + [err + "　→ 记录 {\"residual_left_median\": x, \"residual_right_median\": y}（像素）"]
    for k in ("residual_left_median", "residual_right_median"):
        if k not in d:
            msgs.append(f"✗ 缺少 {k}")
            ok_all = False
            continue
        v = float(d[k])
        good = 0 < v <= 25
        msgs.append(("OK " if good else "✗ ") + f"{k} = {v:.2f} px（要求 0 < v ≤ 25）")
        ok_all &= good
    return ok_all, msgs


def step5():
    msgs, ok_all = [], True
    d, err = need_json("curvature.json")
    if err:
        return False, [err + "　→ 记录 {\"straight_R_m\": ..., \"curve_R_m\": ..., \"offset_m\": ...}"]
    checks = [
        ("straight_R_m", 800.0, 1e9, "直线路段曲率半径应很大（> 800 m）"),
        ("curve_R_m", 150.0, 1200.0, "弯道路段曲率半径应在 150~1200 m"),
        ("offset_m", -1.5, 1.5, "横向偏移绝对值应 < 1.5 m"),
    ]
    for k, lo, hi, hint in checks:
        if k not in d:
            msgs.append(f"✗ 缺少 {k}（{hint}）")
            ok_all = False
            continue
        v = float(d[k])
        good = lo <= v <= hi
        msgs.append(("OK " if good else "✗ ") + f"{k} = {v:.2f}（要求 {lo} ~ {hi}）")
        ok_all &= good
    return ok_all, msgs


def step6():
    msgs, ok_all = [], True
    f, m = need_file("annotated.mp4", 200)
    msgs.append(m)
    ok_all &= f
    d, err = need_json("perf.json")
    if err:
        return False, msgs + [err + "　→ 记录 {\"ms_per_frame\": x, \"frames\": n}"]
    ms = float(d.get("ms_per_frame", 1e9))
    frames = int(d.get("frames", 0))
    g1 = ms <= 130
    msgs.append(("OK " if g1 else "✗ ") + f"平均 {ms:.1f} ms/帧（要求 ≤ 130）")
    g2 = frames >= 100
    msgs.append(("OK " if g2 else "✗ ") + f"处理 {frames} 帧（要求 ≥ 100）")
    ok_all &= g1 and g2
    return ok_all, msgs


STEPS = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, choices=sorted(STEPS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    targets = sorted(STEPS) if args.all else ([args.step] if args.step else [])
    if not targets:
        ap.print_help()
        return 2

    all_ok = True
    for s in targets:
        ok, msgs = STEPS[s]()
        print(f"\n=== Step {s}: {'PASS' if ok else 'FAIL'} ===")
        for m in msgs:
            print(m)
        all_ok &= ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
