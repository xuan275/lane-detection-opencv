# -*- coding: utf-8 -*-
"""车道拟合：直方图定位起点、滑动窗口搜索、二次多项式拟合与残差。"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
sys.path.insert(0, HERE)
import warp as W  # noqa: E402


def histogram_start(bw):
    """在图像下半幅按列统计白点，返回左右车道线的起始 x。"""
    h, w = bw.shape
    hist = np.sum(bw[h // 2:, :], axis=0)
    leftx_base = int(np.argmax(hist[: w // 2]))
    rightx_base = int(np.argmax(hist[w // 2:])) + w // 2
    return leftx_base, rightx_base


def sliding_window(bw, base_x, nwindows=9, margin=100, minpix=50):
    """自底向上逐层搜索，返回白点索引与窗口列表。"""
    h, w = bw.shape
    window_h = h // nwindows
    nz_y, nz_x = bw.nonzero()
    cur = base_x
    inds, wins = [], []
    for k in range(nwindows):
        y_lo = h - (k + 1) * window_h
        y_hi = h - k * window_h
        inside = (nz_y >= y_lo) & (nz_y < y_hi) & (nz_x >= cur - margin) & (nz_x < cur + margin)
        idx = np.flatnonzero(inside)
        inds.append(idx)
        wins.append((cur - margin, cur + margin, y_lo, y_hi))
        if len(idx) > minpix:
            cur = int(np.mean(nz_x[idx]))
    return np.concatenate(inds), wins


def fit_poly(nz_y, nz_x, inds):
    """二次拟合，返回 x = A*y^2 + B*y + C 的 [A, B, C]。"""
    return np.polyfit(nz_y[inds], nz_x[inds], 2)


def residual(nz_y, nz_x, inds, coeffs):
    """白点到拟合曲线的横向距离中位数。"""
    pred = coeffs[0] * nz_y[inds] ** 2 + coeffs[1] * nz_y[inds] + coeffs[2]
    return float(np.median(np.abs(pred - nz_x[inds])))


def draw(bw, wins_l, wins_r, fl, fr, path):
    """画出搜索窗口、车道像素与拟合曲线。"""
    canvas = cv2.cvtColor((bw * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    for wins, color in [(wins_l, (255, 80, 80)), (wins_r, (80, 80, 255))]:
        for x0, x1, y0, y1 in wins:
            cv2.rectangle(canvas, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
    ys = np.arange(bw.shape[0] - 1, -1, -1)
    for f, color in [(fl, (255, 255, 0)), (fr, (0, 255, 255))]:
        xs = f[0] * ys ** 2 + f[1] * ys + f[2]
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(canvas, [pts], False, color, 3)
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(OUT, "calib.npz"))
    K, dist = z["K"], z["dist"]

    bgr = cv2.imread(os.path.join(W.DATA, "test_images", "test2.jpg"))
    img = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
    mask = W.build_mask(img)
    src, dst = W.pick_points()
    warped, _ = W.warp_image((mask * 255).astype(np.uint8), src, dst)
    bw = (warped > 127).astype(np.uint8)

    leftx_base, rightx_base = histogram_start(bw)
    print(f"直方图起点: 左 {leftx_base}  右 {rightx_base}")

    nz_y, nz_x = bw.nonzero()
    li, wins_l = sliding_window(bw, leftx_base)
    ri, wins_r = sliding_window(bw, rightx_base)
    print(f"左车道白点 {len(li)} 个，右车道白点 {len(ri)} 个")

    fl = fit_poly(nz_y, nz_x, li)
    fr = fit_poly(nz_y, nz_x, ri)
    print(f"左曲线 A={fl[0]:.6f} B={fl[1]:.4f} C={fl[2]:.2f}")
    print(f"右曲线 A={fr[0]:.6f} B={fr[1]:.4f} C={fr[2]:.2f}")

    rl = residual(nz_y, nz_x, li, fl)
    rr = residual(nz_y, nz_x, ri, fr)
    print(f"残差中位数: 左 {rl:.2f} px  右 {rr:.2f} px")

    with open(os.path.join(OUT, "fit_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"residual_left_median": round(rl, 3),
                   "residual_right_median": round(rr, 3)}, f, indent=2)
    draw(bw, wins_l, wins_r, fl, fr, os.path.join(OUT, "fit_test2.png"))
    print("已保存 out/fit_stats.json 和 out/fit_test2.png")


if __name__ == "__main__":
    main()
