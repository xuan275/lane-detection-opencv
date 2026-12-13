# -*- coding: utf-8 -*-
"""透视变换：车道梯形四点映射为俯视矩形，并给出倾角与矩阵校验。"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from threshold import combine, direction_mask, hls_s_mask, magnitude_mask, sobel_x_mask  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("LANE_DATA", os.path.join(_ROOT, "data"))
OUT = os.path.join(os.path.dirname(HERE), "out")
IMG_W, IMG_H = 1280, 720


def build_mask(img_rgb):
    """复用四路阈值掩膜。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return combine(sobel_x_mask(gray), magnitude_mask(gray),
                   direction_mask(gray), hls_s_mask(img_rgb))


def lane_angle_deg(warped_mask, split=640):
    """鸟瞰图中车道线相对竖直方向的夹角，取左右两侧较大值。"""
    angles = []
    for lo, hi in [(150, split), (split, 1130)]:
        ys, xs = np.nonzero(warped_mask[360:, lo:hi])
        if len(ys) < 50:
            angles.append(float("nan"))
            continue
        k, _ = np.polyfit(ys + 360, xs + lo, 1)
        angles.append(float(np.degrees(np.arctan(abs(k)))))
    return max(angles) if angles else float("nan")


def pick_points():
    """源梯形与目标矩形的四角，顺序为左下、右下、右上、左上。"""
    src = np.float32([[203, 719], [1097, 719], [688, 451], [592, 451]])
    dst = np.float32([[300, 720], [980, 720], [980, 0], [300, 0]])
    return src, dst


def warp_image(mask_u8, src, dst):
    """返回透视变换后的图像与 3x3 变换矩阵。"""
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(mask_u8, M, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
    return warped, M


def corner_check(src, dst, M):
    """把源四点经 M 变换后与目标点比较，返回最大偏差（像素）。"""
    pts = src.reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    return float(np.max(np.linalg.norm(moved - dst, axis=1)))


def make_compare(img_rgb, warped, src, dst, path):
    """左图画源四点，右图画目标矩形，拼成对比图。"""
    left = img_rgb.copy()
    right = cv2.cvtColor(warped, cv2.COLOR_GRAY2RGB)
    for arr, canvas, color in [(src, left, (255, 0, 0)), (dst, right, (0, 255, 0))]:
        pts = arr.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, color, 2)
        for p in arr.astype(int):
            cv2.circle(canvas, tuple(p), 5, (255, 255, 0), -1)
    canvas = np.hstack([left, right])
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(OUT, "calib.npz"))
    K, dist = z["K"], z["dist"]

    bgr = cv2.imread(os.path.join(DATA, "test_images", "straight_lines1.jpg"))
    img = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)

    mask = build_mask(img)
    mask_u8 = (mask * 255).astype(np.uint8)

    src, dst = pick_points()
    warped, M = warp_image(mask_u8, src, dst)

    err = corner_check(src, dst, M)
    ang = lane_angle_deg(warped)
    print(f"四点回代误差 = {err:.6f} px")
    print(f"鸟瞰图车道线与竖直夹角 = {ang:.2f}°")

    with open(os.path.join(OUT, "warp_check.json"), "w", encoding="utf-8") as f:
        json.dump({"angle_deg": round(ang, 4), "corner_err_px": round(err, 8)}, f, indent=2)
    make_compare(img, warped, src, dst, os.path.join(OUT, "warp_compare.png"))
    print("已保存 out/warp_check.json 和 out/warp_compare.png")


if __name__ == "__main__":
    main()
