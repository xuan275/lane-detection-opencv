# -*- coding: utf-8 -*-
"""相机标定：棋盘角点检测、亚像素优化、坏图剔除、去畸变对比图。"""
import glob
import os

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("LANE_DATA", os.path.join(_ROOT, "data"))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
COLS, ROWS = 9, 6


def make_object_points():
    """返回 54 个棋盘内角点的世界坐标，形状 (54, 3)。"""
    objp = np.zeros((COLS * ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2)
    return objp


def refine_corners(gray, corners):
    """亚像素级细化角点位置。"""
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def save_undistort_compare(img, K, dist, path):
    """去畸变前后左右拼接并保存。"""
    undist = cv2.undistort(img, K, dist, None, K)
    h, w = img.shape[:2]
    canvas = np.hstack([img, undist])
    cv2.line(canvas, (w, 0), (w, h), (0, 0, 255), 2)
    cv2.imwrite(path, canvas)


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA, "camera_cal", "calibration*.jpg")))
    if not files:
        raise SystemExit("camera_cal 下没有标定图")

    objp = make_object_points()
    objpoints, imgpoints = [], []
    ok_names, bad_names = [], []
    gray = None

    for f in files:
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (COLS, ROWS), None)
        if not found:
            bad_names.append(os.path.basename(f))
            continue
        objpoints.append(objp)
        imgpoints.append(refine_corners(gray, corners))
        ok_names.append(os.path.basename(f))

    print(f"成功 {len(ok_names)}/{len(files)}；失败 {len(bad_names)} 张: {bad_names}")
    if len(ok_names) < 6:
        raise SystemExit("可用标定图太少，检查棋盘尺寸是否为 (9,6)")

    rms0, K0, dist0, rvecs0, tvecs0 = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None)
    print(f"[1] 全部 {len(ok_names)} 张：RMS = {rms0:.4f} px")

    per_max = []
    for i, name in enumerate(ok_names):
        proj, _ = cv2.projectPoints(objp, rvecs0[i], tvecs0[i], K0, dist0)
        err = np.linalg.norm(imgpoints[i].reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
        per_max.append(float(err.max()))
        print(f"    {name:<22} mean={err.mean():.3f}  max={err.max():.3f}")

    keep = [i for i in range(len(ok_names)) if per_max[i] <= 3.0]
    dropped = [ok_names[i] for i in range(len(ok_names)) if i not in keep]
    print(f"[2] 剔除 {len(dropped)} 张: {dropped}")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [objpoints[i] for i in keep], [imgpoints[i] for i in keep],
        gray.shape[::-1], None, None)
    print(f"[3] 剔除后 {len(keep)} 张：RMS = {rms:.4f} px")
    print("K =", np.round(K, 3).tolist())
    print("fx/fy =", round(float(K[0, 0] / K[1, 1]), 4))
    print("dist =", np.round(dist.ravel(), 5).tolist())

    np.savez(os.path.join(OUT, "calib.npz"), K=K, dist=dist, rms=np.array(rms))
    print("已保存 out/calib.npz")

    first_ok = os.path.join(DATA, "camera_cal", ok_names[0])
    save_undistort_compare(cv2.imread(first_ok), K, dist,
                           os.path.join(OUT, "undistort_compare.png"))
    print("已保存 out/undistort_compare.png")


if __name__ == "__main__":
    main()
