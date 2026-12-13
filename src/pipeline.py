# -*- coding: utf-8 -*-
"""视频流水线：逐帧检测并按帧间结果绘制车道区域，输出耗时统计。"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fit as F       # noqa: E402
import physics as P   # noqa: E402
import warp as W      # noqa: E402

OUT = os.path.join(LANE, "out")
YM, XM = P.YM_PER_PIX, P.XM_PER_PIX
Y_EVAL = P.Y_EVAL


def detect_full(bw):
    """直方图取起点 + 全窗口搜索。"""
    lx, rx = F.histogram_start(bw)
    nz_y, nz_x = bw.nonzero()
    li, _ = F.sliding_window(bw, lx)
    ri, _ = F.sliding_window(bw, rx)
    return F.fit_poly(nz_y, nz_x, li), F.fit_poly(nz_y, nz_x, ri), len(li) + len(ri)


def detect_fast(bw, fl_prev, fr_prev, margin=80, min_pix=800):
    """以上一帧曲线为约束的局部搜索；点数不足时返回 None。"""
    nz_y, nz_x = bw.nonzero()
    left_side = nz_x < bw.shape[1] // 2
    right_side = ~left_side

    def pick(f, side):
        pred = f[0] * nz_y ** 2 + f[1] * nz_y + f[2]
        return np.flatnonzero((np.abs(nz_x - pred) < margin) & side)

    li = pick(fl_prev, left_side)
    ri = pick(fr_prev, right_side)
    if len(li) < min_pix or len(ri) < min_pix:
        return None
    return F.fit_poly(nz_y, nz_x, li), F.fit_poly(nz_y, nz_x, ri), len(li) + len(ri)


def to_meter_coeffs(f_px):
    """像素坐标系数换算为米制系数。"""
    a, b, c = f_px
    return np.array([a * XM / YM ** 2, b * XM / YM, c * XM])


def metrics(fl_px, fr_px):
    """返回左右平均曲率半径（米）与横向偏移（米）。"""
    y_m = Y_EVAL * YM
    r_l = P.curvature_radius(to_meter_coeffs(fl_px), y_m)
    r_r = P.curvature_radius(to_meter_coeffs(fr_px), y_m)
    return (r_l + r_r) / 2, P.lane_offset(fl_px, fr_px)


def draw_lane(img_rgb, fl, fr, minv, text_lines):
    """把车道区域反投影回原图，并叠加文字。"""
    h, w = img_rgb.shape[:2]
    ys = np.arange(h - 1, -1, -1)
    lx = fl[0] * ys ** 2 + fl[1] * ys + fl[2]
    rx = fr[0] * ys ** 2 + fr[1] * ys + fr[2]
    poly = np.zeros_like(img_rgb)
    pts = np.vstack([np.stack([lx, ys], axis=1),
                     np.stack([rx, ys], axis=1)[::-1]]).astype(np.int32)
    cv2.fillPoly(poly, [pts], (0, 255, 0))
    poly = cv2.warpPerspective(poly, minv, (w, h))
    out = cv2.addWeighted(img_rgb, 1.0, poly, 0.3, 0)
    for i, line in enumerate(text_lines):
        cv2.putText(out, line, (24, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return out


def make_geometry():
    z = np.load(os.path.join(OUT, "calib.npz"))
    K, dist = z["K"], z["dist"]
    src, dst = W.pick_points()
    M = cv2.getPerspectiveTransform(src, dst)
    return K, dist, M, np.linalg.inv(M)


def run(mode="fast", max_frames=300, video_out="annotated.mp4", save_frame=None):
    K, dist, M, minv = make_geometry()
    cap = cv2.VideoCapture(os.path.join(W.DATA, "project_video.mp4"))
    if not cap.isOpened():
        raise SystemExit("无法打开 project_video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = total if max_frames <= 0 else min(max_frames, total)

    writer = None
    if mode in ("fast", "both"):
        writer = cv2.VideoWriter(os.path.join(OUT, video_out),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)
    src_pts, dst_pts = W.pick_points()

    fl = fr = None
    times, radii, offsets, curve_diffs = [], [], [], []
    fallback = 0
    n = 0
    t_wall = time.perf_counter()

    while n < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        img = cv2.remap(bgr, map1, map2, interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = W.build_mask(img)
        warped, _ = W.warp_image((mask * 255).astype(np.uint8), src_pts, dst_pts)
        bw = (warped > 127).astype(np.uint8)

        if fl is None:
            fl, fr, _ = detect_full(bw)
        else:
            got = detect_fast(bw, fl, fr)
            if got is None:
                got = detect_full(bw)
                fallback += 1
            fl, fr, _ = got

        r, off = metrics(fl, fr)
        radii.append(r)
        offsets.append(off)

        if mode == "both":
            fs_l, fs_r, _ = detect_full(bw)
            ys = np.arange(300, 720)
            dl = np.abs((fl[0] * ys ** 2 + fl[1] * ys + fl[2]) - (fs_l[0] * ys ** 2 + fs_l[1] * ys + fs_l[2]))
            dr = np.abs((fr[0] * ys ** 2 + fr[1] * ys + fr[2]) - (fs_r[0] * ys ** 2 + fs_r[1] * ys + fs_r[2]))
            curve_diffs.append(float(np.mean(np.concatenate([dl, dr]))))

        times.append((time.perf_counter() - t0) * 1000)

        if writer is not None:
            out = draw_lane(img, fl, fr, minv,
                            [f"R = {r:7.1f} m", f"offset = {off:+.2f} m"])
            if save_frame is not None and n == save_frame:
                cv2.imwrite(os.path.join(OUT, "lane_frame.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            writer.write(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

        n += 1
        if n % 50 == 0:
            print(f"  {n}/{limit} 帧  平均 {sum(times) / len(times):.1f} ms/帧")

    cap.release()
    if writer is not None:
        writer.release()

    mean_ms = sum(times) / len(times)
    perf = {
        "mode": mode,
        "frames": n,
        "ms_per_frame": round(mean_ms, 2),
        "fps": round(1000 / mean_ms, 1),
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "video_fps": fps,
        "realtime_ratio": round(mean_ms * fps / 1000, 2),
        "fallback_frames": fallback,
        "radius_mean_m": round(float(np.mean(radii)), 1),
        "radius_std_m": round(float(np.std(radii)), 1),
        "offset_mean_m": round(float(np.mean(offsets)), 3),
        "offset_std_m": round(float(np.std(offsets)), 3),
    }
    if curve_diffs:
        perf["fast_vs_slow_mean_px"] = round(float(np.mean(curve_diffs)), 2)
        perf["fast_vs_slow_p95_px"] = round(float(np.percentile(curve_diffs, 95)), 2)

    with open(os.path.join(OUT, "perf.json"), "w", encoding="utf-8") as f:
        json.dump(perf, f, ensure_ascii=False, indent=2)
    print(json.dumps(perf, ensure_ascii=False, indent=2))
    print("已保存 out/perf.json" + ("、out/annotated.mp4" if writer is not None else ""))
    return perf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("max_frames", nargs="?", type=int, default=300, help="0 表示整段视频")
    ap.add_argument("--mode", choices=["fast", "slow", "both"], default="fast")
    args = ap.parse_args()
    run(mode=args.mode, max_frames=args.max_frames,
        save_frame=min(120, args.max_frames or 120))
