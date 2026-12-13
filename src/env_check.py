# -*- coding: utf-8 -*-
"""环境自检：Python、OpenCV、numpy、数据与各步骤产物。"""
import glob
import os
import platform
import sys

LANE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("LANE_DATA", os.path.join(_ROOT, "data"))
ok_all = True


def line(ok, text):
    global ok_all
    ok_all &= ok
    print(("  OK  " if ok else "  x   ") + text)


print("=" * 62)
print("车道线检测复现 · 环境自检")
print("=" * 62)

v = sys.version_info
line(v.major == 3 and v.minor >= 9, f"Python {v.major}.{v.minor}.{v.micro}（需要 3.9 以上）")
line(platform.system() == "Windows", f"操作系统 {platform.system()} {platform.release()}")

try:
    import cv2
    line(cv2.__version__ >= "4.0", f"opencv-python {cv2.__version__}")
except Exception as e:  # noqa: BLE001
    line(False, f"opencv-python 导入失败：{e}")

try:
    import numpy as np
    line(True, f"numpy {np.__version__}")
except Exception as e:  # noqa: BLE001
    line(False, f"numpy 导入失败：{e}")

print("-" * 62)
line(os.path.exists(os.path.join(DATA, "project_video.mp4")), f"视频 {DATA}\\project_video.mp4")
cals = glob.glob(os.path.join(DATA, "camera_cal", "calibration*.jpg"))
line(len(cals) == 20, f"标定图 {len(cals)} 张（应为 20）")
imgs = glob.glob(os.path.join(DATA, "test_images", "*.jpg"))
line(len(imgs) >= 8, f"测试图 {len(imgs)} 张（应为 8）")

print("-" * 62)
for f, desc in [("out/calib.npz", "标定结果"),
                ("out/mask_stats.json", "掩膜统计"),
                ("out/warp_check.json", "透视校验"),
                ("out/fit_stats.json", "拟合残差"),
                ("out/curvature.json", "曲率与偏移"),
                ("out/perf.json", "耗时统计")]:
    line(os.path.exists(os.path.join(LANE, f)), f"{f:<24} {desc}")

print("=" * 62)
print("结论：" + ("环境齐了，可以开始跑" if ok_all else "还有缺项，按上面的 x 逐个补"))
print("=" * 62)
sys.exit(0 if ok_all else 1)
