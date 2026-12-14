---
name: bird-detect-crop
description: 用 YOLO11 识别照片中的鸟，并按鸟的位置批量裁成 16:9 图片（默认 1920x1080），输出预览拼图与检测报告；包含 CPU 安装、模型选择、小目标与误检处理、裁剪构图及质检流程。
whenToUse: 当用户要求从一批鸟类照片中自动识别鸟的位置、把鸟裁成 16:9 壁纸或视频素材、批量裁切观鸟照片、调整已有鸟类裁图的松紧，或重做一批 16:9 鸟图时使用。
---

# 鸟类识别与 16:9 批量裁剪

用 YOLO11 找出一批照片里的鸟，围绕主鸟裁成 16:9，输出成品图、预览拼图和 JSON 报告。下面的脚本路径都相对本 skill 目录。

## 先看硬约束

1. **远摄小目标默认用 YOLO11x，不要用 n。** 鸟只占全图 0.2%–6% 时，`yolo11n` 在低分辨率会漏检，调高到 3840 后又常把树枝、树皮当成鸟。默认模型是 `yolo11x.pt`，推理尺寸 `3840`。想快才降级到 `yolo11s.pt` + `2560`，但要先看结果。
2. **按面积过滤误检。** 默认丢弃面积小于全图 `0.2%` 的检测框，专治花芽、枝节这类高置信度小误检。若确实有非常小的鸟，再用 `--min-area-pct` 调低。
3. **只裁不画。** 脚本只做中心 16:9 裁剪和缩放，不做扩图、补背景或竖向转横向。原图里鸟太小就必然放大，原图失焦就仍然失焦；不要承诺变清晰。
4. **默认输出 1920×1080。** 尺寸稳定、放大倍数小；需要 4K 时传 `--target-height 2160`，但小目标裁图的细节不会因此增加。
5. **多鸟只取主鸟。** 默认 `--mode main`，只裁置信度最高的一只。多鸟同框要 `--mode union`（全部装进一张）或 `--mode each`（每只各出一张，文件名加 `_bird1`、`_bird2`）。
6. **原图绝不覆盖。** 输出默认写到输入目录同级的 `<输入目录名>_16x9`。裁剪前先读一遍原图，保留原文件名以便对照。
7. **必须看预览拼图再交付。** 检测模型会挑错，`contact_sheet.jpg` 是最终质量闸门；同时核对每张都是 16:9、数量对得上。
8. **速度预期（CPU）。** `yolo11x` + 3840 约 12 秒/张，38 张约 7–8 分钟；`yolo11s` 约 2 秒/张。没有 GPU 也能跑。

## 环境准备

首次使用先跑 bootstrap：安装/检查 ultralytics，并下载权重到 `%LOCALAPPDATA%\bird-detect-crop\models`。

```powershell
powershell -ExecutionPolicy Bypass -File "<skill>\scripts\bootstrap.ps1"
```

- 需要额外准备 `yolo11s.pt` / `yolo11n.pt` 时加 `-WithFastModels`。
- pip 直连 PyPI 慢时，bootstrap 会优先用 `https://pypi.tuna.tsinghua.edu.cn/simple`。
- 权重从 GitHub 下载慢时，bootstrap 会用 `ghfast.top` / `gh-proxy.com` 镜像，并调用 `download_parallel.py` 分段下载。
- 已经有 ultralytics 和权重时，bootstrap 只做检查，不会重装。
- 脚本先在显式路径、`BIRD_CROP_MODEL_DIR`、`%LOCALAPPDATA%\bird-detect-crop\models`、`~/.cache/bird-detect-crop/models` 里找权重，都找不到才让 Ultralytics 自己下载。

## 工作流

### 1. 盘点输入

- 统计图片数量、像素尺寸、横向/竖向。
- 横向 3:2 或 4:3 的原图裁成 16:9 没问题；竖向图会被砍掉大量上下内容，先提醒用户，必要时应改用扩图/生成式扩展，而不是硬裁。
- 确认鸟是大体可辨认的主体；如果鸟只占几个像素，先说明裁剪后只能得到模糊放大图。

### 2. 运行裁剪

```powershell
python "<skill>\scripts\bird_crop_16x9.py" --input "C:\path\to\photos"
```

默认行为：`yolo11x.pt` + CPU + 3840 推理 + 主鸟 + 鸟高占画面 60% + 1920×1080。

输出目录：

```text
<输入目录名>_16x9/
├─ <原文件名>.jpg          # 16:9 成品
├─ contact_sheet.jpg       # 预览拼图，标注文件名与置信度
├─ report.json             # 全部检测框、选中的框、裁剪框
└─ README.txt              # 本次参数与重跑说明
```

`report.json` 每项包含 `status`（`ok` / `no_bird` / `error`）、`detections`（全部原始检测）、`used_detections`（过滤后参与裁剪的检测）、`outputs[].crop_box`（原图像素坐标）。

### 3. 质检

- 看 `contact_sheet.jpg`：每张应能一眼看到完整或基本完整的鸟，不能是空枝、树干或花芽。
- 核对成品数量与输入数量；`no_bird` 和 `error` 条目要根据用户要求决定补检还是跳过。
- 验证输出尺寸是 16:9（默认 1920×1080）。
- 抽查飞鸟/展翅图：默认 60% 鸟高在个别图中可能切到翼尖，改用 `--subject-height 0.55` 或 `0.5` 重跑。
- 抽查极小目标：若剪影被裁掉，检查 `report.json` 里是否因面积过滤被丢，必要时降低 `--min-area-pct`。

### 4. 交付

向用户报告：成功张数、跳过/失败原因、输出目录、默认分辨率、主鸟/多鸟模式、预览拼图路径。明确说明原图中小目标放大后的清晰度限制，以及多鸟图当前裁的是哪一只。

## 常用参数

| 参数 | 默认 | 用途 |
|---|---|---|
| `--input` | 必填 | 输入图片目录 |
| `--output` | 输入目录同级 `<名>_16x9` | 输出目录 |
| `--model` | `yolo11x.pt` | 权重；慢机可换 `yolo11s.pt` |
| `--imgsz` | `3840` | 推理尺寸；小目标要高清，慢机可降 `2560` |
| `--conf` | `0.10` | 置信度阈值 |
| `--min-area-pct` | `0.2` | 鸟框面积占全图最小百分比，过滤花芽/枝节 |
| `--mode` | `main` | `main` 主鸟 / `union` 全部鸟并集 / `each` 每鸟一张 |
| `--subject-height` | `0.60` | 鸟高占裁剪高度比例，越大越紧 |
| `--subject-width` | `0.88` | 鸟宽占裁剪宽度上限 |
| `--target-height` | `1080` | 输出高度，宽度自动 16:9 |
| `--device` | `cpu` | 有 NVIDIA GPU 时可传 `0` 或 `cuda:0` |
| `--recursive` | 关 | 递归子目录 |
| `--no-contact-sheet` | 关 | 不生成预览拼图 |
| `--quality` | `95` | JPEG 质量 |

## 常见调整

| 现象 | 处理 |
|---|---|
| 鸟太小或检测不到 | 确认用 `yolo11x.pt` 和 `--imgsz 3840`；再降 `--min-area-pct` |
| 选到树枝、树干等误检 | 提高 `--min-area-pct` 或 `--conf`；仍不行就检查 `report.json` 的框，必要时用手工框裁 |
| 裁得太紧 | 降 `--subject-height`（如 `0.5`） |
| 裁得太松 | 升 `--subject-height`（如 `0.7`） |
| 多只鸟想出多张/一张 | `--mode each` 或 `--mode union` |
| 想输出 4K | `--target-height 2160` |
| 太慢 | `--model yolo11s.pt --imgsz 2560`，并先抽查小目标是否漏检 |
| 竖图强行裁 16:9 丢内容 | 先告知用户；考虑扩图或改用原比例，不要假装纯裁剪能保留全部主体 |
| pip 安装卡住 | 用清华镜像：`python -m pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 权重下载卡住 | 跑 `scripts\bootstrap.ps1`，或用 `download_parallel.py` 分段下载 |

## 案例与脚本

- `scripts/bird_crop_16x9.py`：检测 + 裁剪主程序。
- `scripts/bootstrap.ps1`：CPU 环境与权重准备。
- `scripts/download_parallel.py`：镜像权重分段并行下载。
- `references/case-38-photos.md`：38 张 8K 观鸟照片的实测参数、坑和结果。

原始输入、参数、耗时和输出位置要写进交付说明；同一批图重跑时尽量沿用同一组参数，方便用户对比。
