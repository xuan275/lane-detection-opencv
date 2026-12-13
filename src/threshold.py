# -*- coding: utf-8 -*-
"""多通道阈值：Sobel-x、梯度幅值、梯度方向、HLS 饱和度四路掩膜及合成。"""
import json
import os

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("LANE_DATA", os.path.join(_ROOT, "data"))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")

TILES = ["test1.jpg", "test2.jpg", "test3.jpg", "test4.jpg",
         "test5.jpg", "test6.jpg", "straight_lines1.jpg", "straight_lines2.jpg"]


def sobel_x_mask(gray, thresh=(50, 255)):
    """x 方向梯度阈值，返回 0/1 float32。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    np.abs(gx, out=gx)
    nmax = float(gx.max()) or 1.0
    lo, hi = nmax * thresh[0] / 255.0, nmax * thresh[1] / 255.0
    return ((gx >= lo) & (gx <= hi)).astype(np.float32)


def magnitude_mask(gray, ksize=3, thresh=(50, 255)):
    """梯度幅值阈值。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    nmax = float(mag.max()) or 1.0
    lo, hi = nmax * thresh[0] / 255.0, nmax * thresh[1] / 255.0
    return ((mag >= lo) & (mag <= hi)).astype(np.float32)


def direction_mask(gray, ksize=15, thresh=(0.7, 1.3)):
    """梯度方向阈值，单位为弧度。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    np.abs(gx, out=gx)
    np.abs(gy, out=gy)
    ang = cv2.phase(gx, gy, angleInDegrees=False)
    return ((ang >= thresh[0]) & (ang <= thresh[1])).astype(np.float32)


def hls_s_mask(img_rgb, thresh=(170, 255)):
    """HLS 饱和度通道阈值。"""
    hls = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HLS)
    s = hls[:, :, 2]
    return ((s > thresh[0]) & (s <= thresh[1])).astype(np.float32)


def combine(abs_bin, mag_bin, dir_bin, hls_bin):
    """四路掩膜按位投票。"""
    a = abs_bin > 0.5
    m = mag_bin > 0.5
    d = dir_bin > 0.5
    h = hls_bin > 0.5
    return (a | (m & d) | h).astype(np.float32)


def make_panels(img_rgb, abs_bin, mag_bin, dir_bin, hls_bin, combined, path):
    """六格对比图。"""
    tiles = []
    for im, label in [(img_rgb, "1. raw"),
                      (abs_bin * 255, "2. sobel-x"),
                      (mag_bin * 255, "3. magnitude"),
                      (dir_bin * 255, "4. direction"),
                      (hls_bin * 255, "5. HLS-S"),
                      (combined * 255, "6. combined")]:
        g = im.astype(np.uint8) if im.ndim == 2 else im
        if g.ndim == 2:
            g = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        tile = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
    canvas = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(OUT, "calib.npz"))
    K, dist = z["K"], z["dist"]

    stats = {}
    for name in TILES:
        bgr = cv2.imread(os.path.join(DATA, "test_images", name))
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = cv2.undistort(img, K, dist, None, K)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        abs_bin = sobel_x_mask(gray)
        mag_bin = magnitude_mask(gray)
        dir_bin = direction_mask(gray)
        hls_bin = hls_s_mask(img)
        combined = combine(abs_bin, mag_bin, dir_bin, hls_bin)

        ratio = float(combined.mean())
        stats[name] = {"ratio": round(ratio, 5)}
        print(f"{name:<22} sobel-x {abs_bin.mean():6.2%}  magnit. {mag_bin.mean():6.2%}  "
              f"direct. {dir_bin.mean():6.2%}  HLS-S {hls_bin.mean():6.2%}  合成 {ratio:6.2%}")

        if name == "test2.jpg":
            make_panels(img, abs_bin, mag_bin, dir_bin, hls_bin, combined,
                        os.path.join(OUT, "thresh_panels.png"))

    with open(os.path.join(OUT, "mask_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("已保存 out/mask_stats.json 和 out/thresh_panels.png")


if __name__ == "__main__":
    main()
