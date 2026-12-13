# -*- coding: utf-8 -*-
r"""下载复现所需数据到 data/ 目录。

用法（在仓库根目录）：
    powershell -ExecutionPolicy Bypass -File scripts\get_data.ps1
    powershell -ExecutionPolicy Bypass -File scripts\get_data.ps1 -Proxy http://127.0.0.1:7897

数据来自原项目 georgesung/advanced_lane_detection，仅用于学习复现。
"""
param(
    [string]$Proxy = "",
    [string]$Base = "https://raw.githubusercontent.com/georgesung/advanced_lane_detection/master"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root "data"
New-Item -ItemType Directory -Force -Path (Join-Path $data "camera_cal"), (Join-Path $data "test_images") | Out-Null

$curlArgs = @("-sSL", "--fail", "--retry", "3")
if ($Proxy) { $curlArgs += @("-x", $Proxy) }

function Get-File($url, $out) {
    if (Test-Path $out) {
        Write-Host ("skip   " + (Split-Path -Leaf $out))
        return
    }
    Write-Host ("fetch  " + (Split-Path -Leaf $out))
    & curl.exe @curlArgs -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "下载失败: $url" }
}

Get-File "$Base/project_video.mp4" (Join-Path $data "project_video.mp4")

1..20 | ForEach-Object {
    $n = "calibration$_.jpg"
    Get-File "$Base/camera_cal/$n" (Join-Path $data "camera_cal" $n)
}

@("test1", "test2", "test3", "test4", "test5", "test6",
  "straight_lines1", "straight_lines2") | ForEach-Object {
    $n = "$_.jpg"
    Get-File "$Base/test_images/$n" (Join-Path $data "test_images" $n)
}

Write-Host ""
Write-Host "数据已就位: $data"
Get-ChildItem $data -Recurse -File | Measure-Object Length -Sum |
    ForEach-Object { "共 {0} 个文件, {1:N1} MB" -f $_.Count, ($_.Sum / 1MB) }
