# -*- coding: utf-8 -*-
"""物理量换算：像素到米、曲率半径、横向偏移。"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fit as F     # noqa: E402
import warp as W    # noqa: E402

OUT = os.path.join(LANE, "out")

YM_PER_PIX = 30.0 / 720
XM_PER_PIX = 3.7 / 700
Y_EVAL = 719


def to_meters(nz_y, nz_x, inds, ym_per_pix=YM_PER_PIX, xm_per_pix=XM_PER_PIX):
    """用米制坐标重新拟合，返回 [A, B, C]。"""
    return np.polyfit(nz_y[inds] * ym_per_pix, nz_x[inds] * xm_per_pix, 2)


def curvature_radius(fit_m, y_eval_m):
    """曲率半径 R = (1 + (2Ay + B)^2)^1.5 / |2A|，单位米。"""
    a, b = fit_m[0], fit_m[1]
    return float(((1 + (2 * a * y_eval_m + b) ** 2) ** 1.5) / abs(2 * a))


def lane_offset(fl_px, fr_px, y_eval_px=Y_EVAL, img_w=1280, xm_per_pix=XM_PER_PIX):
    """车道中心与画面中心的横向偏差，单位米，正数表示车偏左。"""
    lx = fl_px[0] * y_eval_px ** 2 + fl_px[1] * y_eval_px + fl_px[2]
    rx = fr_px[0] * y_eval_px ** 2 + fr_px[1] * y_eval_px + fr_px[2]
    return float((img_w / 2 - (lx + rx) / 2) * xm_per_pix)


def analyse(name):
    """跑完前四步，返回左右平均曲率半径与横向偏移。"""
    z = np.load(os.path.join(OUT, "calib.npz"))
    K, dist = z["K"], z["dist"]
    bgr = cv2.imread(os.path.join(W.DATA, "test_images", name))
    img = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
    mask = W.build_mask(img)
    warped, _ = W.warp_image((mask * 255).astype(np.uint8), *W.pick_points())
    bw = (warped > 127).astype(np.uint8)

    lx_base, rx_base = F.histogram_start(bw)
    nz_y, nz_x = bw.nonzero()
    li, _ = F.sliding_window(bw, lx_base)
    ri, _ = F.sliding_window(bw, rx_base)
    fl_px = F.fit_poly(nz_y, nz_x, li)
    fr_px = F.fit_poly(nz_y, nz_x, ri)

    y_m = Y_EVAL * YM_PER_PIX
    r_left = curvature_radius(to_meters(nz_y, nz_x, li), y_m)
    r_right = curvature_radius(to_meters(nz_y, nz_x, ri), y_m)
    offset = lane_offset(fl_px, fr_px)
    r_avg = (r_left + r_right) / 2

    print(f"{name:<22} 左 {r_left:9.1f} m   右 {r_right:9.1f} m   "
          f"平均 {r_avg:9.1f} m   偏移 {offset:+.2f} m")
    return r_avg, offset


def main():
    os.makedirs(OUT, exist_ok=True)
    r_straight, _ = analyse("straight_lines1.jpg")
    r_curve, offset = analyse("test5.jpg")

    with open(os.path.join(OUT, "curvature.json"), "w", encoding="utf-8") as f:
        json.dump({"straight_R_m": round(r_straight, 1),
                   "curve_R_m": round(r_curve, 1),
                   "offset_m": round(offset, 3)}, f, indent=2)
    print("已保存 out/curvature.json")


if __name__ == "__main__":
    main()
