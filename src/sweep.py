# -*- coding: utf-8 -*-
"""参数实验：分别改动阈值、窗口半宽、透视四点、窗口层数，观察指标变化。"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit as F       # noqa: E402
import threshold as T  # noqa: E402
import warp as W      # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")
z = np.load(os.path.join(OUT, "calib.npz"))
K, DIST = z["K"], z["dist"]


def load(name):
    bgr = cv2.imread(os.path.join(W.DATA, "test_images", name))
    return cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, DIST, None, K)


def mask_of(img):
    return W.build_mask(img)


def warped_bw(img):
    m = mask_of(img)
    w, _ = W.warp_image((m * 255).astype(np.uint8), *W.pick_points())
    return (w > 127).astype(np.uint8)


def fit_once(bw, margin=100, minpix=50, nwindows=9):
    lx, rx = F.histogram_start(bw)
    nz_y, nz_x = bw.nonzero()
    li, _ = F.sliding_window(bw, lx, nwindows=nwindows, margin=margin, minpix=minpix)
    ri, _ = F.sliding_window(bw, rx, nwindows=nwindows, margin=margin, minpix=minpix)
    fl, fr = F.fit_poly(nz_y, nz_x, li), F.fit_poly(nz_y, nz_x, ri)
    return F.residual(nz_y, nz_x, li, fl), F.residual(nz_y, nz_x, ri, fr), len(li), len(ri)


img2, img5 = load("test2.jpg"), load("test5.jpg")
img1 = load("straight_lines1.jpg")

print("\nA. HLS-S 阈值 -> 掩膜占比")
print(f"{'阈值':<14}{'test2':>10}{'test5':>10}")
for lo in (150, 170, 200):
    print(f"({lo}, 255){'':<4}{T.hls_s_mask(img2, thresh=(lo, 255)).mean():>9.2%}"
          f"{T.hls_s_mask(img5, thresh=(lo, 255)).mean():>10.2%}")

bw2 = warped_bw(img2)

print("\nB. 搜索窗口半宽 margin -> 拟合残差（test2）")
print(f"{'margin':<10}{'左残差':>10}{'右残差':>10}{'左点数':>10}{'右点数':>10}")
for mg in (60, 100, 140):
    rl, rr, nl, nr = fit_once(bw2, margin=mg)
    print(f"{mg:<10}{rl:>9.2f}{rr:>10.2f}{nl:>10}{nr:>10}")

print("\nC. 透视四点（远处两点各内收 20 px）-> 鸟瞰车道线倾角（直道图）")
src, dst = W.pick_points()
src2 = src.copy()
src2[2][0] -= 20
src2[3][0] += 20
for tag, s in [("原始四点", src), ("内收 20px", src2)]:
    w, _ = W.warp_image((mask_of(img1) * 255).astype(np.uint8), s, dst)
    print(f"{tag:<12}夹角 {W.lane_angle_deg(w):.2f}°")

print("\nD. 窗口层数 nwindows -> 点数与残差（test2）")
print(f"{'nwindows':<10}{'左残差':>10}{'右残差':>10}{'左点数':>10}{'右点数':>10}")
for nw in (6, 9, 12):
    rl, rr, nl, nr = fit_once(bw2, nwindows=nw)
    print(f"{nw:<10}{rl:>9.2f}{rr:>10.2f}{nl:>10}{nr:>10}")
