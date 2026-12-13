# 车道线检测复现（OpenCV 传统视觉）

用纯传统视觉方法实现一条可用的车道线检测流水线：**相机标定 → 去畸变 → 多通道阈值 → 透视变换 → 滑动窗口搜索 → 二次拟合 → 曲率与横向偏移 → 视频叠加**。没有深度学习，没有 GPU。

复现自开源项目 [georgesung/advanced_lane_detection](https://github.com/georgesung/advanced_lane_detection)（Udacity 自动驾驶课程作业）。本仓库的代码是按同样思路重新实现的，并补充了逐段验证、参数实验和性能优化。

## 结果

| 步骤 | 指标 | 本机结果 |
| --- | --- | --- |
| 相机标定 | 重投影误差 RMS | **0.835 px**（原项目实现 1.185 px） |
| 多通道阈值 | 掩膜非零像素占比 | 1.48% ~ 10.98%（8 张测试图） |
| 透视变换 | 鸟瞰图中车道线相对竖直的倾角 | **1.13°**；四点回代误差 0.000000 px |
| 车道拟合 | 白点到曲线的横向距离中位数 | 左 9.61 px / 右 13.84 px |
| 物理量换算 | 直道 / 弯道曲率半径 | 6908 m / 298 m；横向偏移 −0.11 m |
| 视频流水线 | 单帧耗时 | **28.8 ms（34.7 fps）**，300 帧无失败 |

![输出](results/lane_frame.png)

左上是实时计算的曲率半径与横向偏移，绿色区域为检测出的车道。

## 快速开始

```powershell
# 1. 装依赖
python -m pip install -r requirements.txt

# 2. 下载数据（约 24 MB，来自原项目；国内可加代理参数）
powershell -ExecutionPolicy Bypass -File scripts\get_data.ps1 -Proxy http://127.0.0.1:7897

# 3. 一次跑完六步 + 参数实验 + 指标总表
go.cmd all
```

数据也可以自己放在 `data/` 下，或用环境变量指定：

```powershell
$env:LANE_DATA = "D:\somewhere\my_data"
```

## 六步与验证方式

```powershell
go.cmd calibrate   # 标定 → out/calib.npz、out/undistort_compare.png
go.cmd threshold   # 四路掩膜 → out/mask_stats.json、out/thresh_panels.png
go.cmd warp        # 透视变换 → out/warp_check.json、out/warp_compare.png
go.cmd fit         # 滑动窗口拟合 → out/fit_stats.json、out/fit_test2.png
go.cmd physics     # 曲率与偏移 → out/curvature.json
go.cmd pipeline 300  # 视频流水线 → out/perf.json、out/annotated.mp4

go.cmd check 1     # 每步都有自动判分：PASS / FAIL + 指标
go.cmd summary     # 汇总成一张表
```

顺序不能换：后一步读前一步存的产物（例如透视要读标定得到的 `calib.npz`）。

## 参数实验

```powershell
go.cmd sweep
```

| 参数 | 改动 | 观察 |
| --- | --- | --- |
| HLS 饱和度阈值 | 150 / 170 / 200 | 黄色土坡噪声 9.09% → 7.45% → 5.98%，但强光下的黄线也会丢 |
| 搜索窗口半宽 margin | 60 / 100 / 140 | 残差 9.29 → 9.61 → 9.62 px，窗口再放大只会多吸噪声 |
| 透视四点 | 远处两点内收 20 px | 倾角 1.13° → **17.56°**，这一步对取点极敏感 |
| 窗口层数 nwindows | 6 / 9 / 12 | 第一版三者结果完全相同——查出一行代码写在了循环外 |

最后一条是本仓库最有价值的发现：控制窗口中心移动的语句写在 `for` 循环外面，导致所有层都用同一个起点搜索。**这种缺陷不报错、不影响运行，只有做参数实验才会暴露**。修正后结果与原项目实现逐项一致（白点 27430 / 14265，残差 9.61 / 13.84 px）。

![滑动窗口](results/fit_test2.png)

## 性能

第一版 142 ms/帧（7 fps），逐段计时找到两处瓶颈：

| 环节 | 优化前 | 优化后 | 做法 |
| --- | --- | --- | --- |
| 四路掩膜 | 107.1 ms | 25.3 ms | Sobel 用 32 位浮点；把「归一化到 0~255 再比阈值」改为「原始值直接与最大值乘阈值比较」 |
| 去畸变 | 10.8 ms | 1.4 ms | 预建映射表 + `remap` 查表（输出与原方案逐像素一致） |
| 透视四点 | 每帧取两次 | 循环外缓存 | 重复构造数组属于无效开销 |

合计 142 ms → 28.8 ms。耗时随机器负载波动，空闲时 28.8 ms，有后台程序时约 43 ms。

## 目录结构

```
src/calibrate.py    96 行   标定：角点、亚像素、坏图剔除、去畸变对比
src/threshold.py   114 行   四路掩膜与投票合成
src/warp.py         99 行   透视变换、倾角测量、四点回代校验
src/fit.py         106 行   直方图起点、滑动窗口、二次拟合、残差
src/physics.py      82 行   像素到米、曲率半径、横向偏移
src/pipeline.py    195 行   视频流水线、两种检测路径、耗时统计
src/sweep.py        74 行   四组参数实验
src/summary.py      72 行   指标总表
src/env_check.py    58 行   环境与数据自检
check.py                    六步自动判分
go.cmd                      单入口命令
docs/复现手册.md            四阶段复现步骤与踩坑记录
scripts/get_data.ps1        下载数据
results/                    指标总表、耗时统计、结果图
```

## 已知局限

1. 右侧上部会被路边白色物体（远处车辆、标牌）吸引，曲线外翻——只按白点密度搜索，缺少车道连续性约束。
2. 颜色阈值对场景敏感：大片黄色土坡会让 HLS 通道误检（test5 单路占比 7.45%）。
3. 透视四点按 1280×720 硬编码，换分辨率需按比例缩放。
4. 单位换算按标准车道宽 3.7 m 估算，未做实测标定，曲率绝对值有约 ±10% 系统误差。

## 致谢与许可

- 数据与思路来自 [georgesung/advanced_lane_detection](https://github.com/georgesung/advanced_lane_detection)，该仓库未声明许可证，数据版权归原作者，本仓库仅用于学习复现，不用于商用。
- 本仓库自己的代码以 MIT 许可发布，见 LICENSE。
