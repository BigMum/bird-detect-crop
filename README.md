# bird-detect-crop

DeepSeek Harness (DSH) skill：用 YOLO11 识别照片中的鸟，并按鸟的位置批量裁成 16:9 图片（默认 1920×1080），同时输出预览拼图和检测报告。

## 内容

- `SKILL.md`：技能说明、硬约束、工作流、参数与质检
- `scripts/bird_crop_16x9.py`：检测与裁剪主程序
- `scripts/bootstrap.ps1`：安装 Ultralytics、准备权重（Windows PowerShell）
- `scripts/download_parallel.py`：GitHub 权重镜像分段并行下载
- `references/case-38-photos.md`：38 张 8K 观鸟照片实测案例

## 安装为本地 skill

把整个目录放到 DSH 的 skills 目录，Windows 默认是：

```text
C:\Users\<你的用户名>\.dsh\skills\bird-detect-crop\
```

之后新开一个会话，智能体即可在技能目录中看到 `bird-detect-crop`。

## 快速开始

准备 CPU 环境和 `yolo11x.pt` 权重（优先用清华镜像安装，权重走镜像分段下载）：

```powershell
powershell -ExecutionPolicy Bypass -File "scripts\bootstrap.ps1"
```

批量检测并裁剪：

```powershell
python "scripts\bird_crop_16x9.py" --input "C:\path\to\photos"
```

默认行为：

- 模型 `yolo11x.pt`，推理尺寸 `3840`，CPU
- 只检测 COCO 的 `bird` 类
- 丢弃面积小于全图 `0.2%` 的误检（花芽、枝节）
- 取置信度最高的主鸟，按 16:9 裁剪
- 输出 1920×1080 到输入目录同级的 `<输入目录名>_16x9`
- 生成 `contact_sheet.jpg`、`report.json`、`README.txt`

## 常用选项

| 选项 | 说明 |
|---|---|
| `--mode main` | 默认，只裁主鸟 |
| `--mode union` | 所有鸟的并集裁进一张 |
| `--mode each` | 每只鸟各出一张，文件名加 `_bird1`、`_bird2` |
| `--subject-height 0.60` | 鸟高占画面比例，越大越紧 |
| `--target-height 2160` | 输出 3840×2160 |
| `--min-area-pct 0.2` | 过滤极小误检 |
| `--model yolo11s.pt --imgsz 2560` | 更快，但小目标召回会下降 |
| `--device 0` | 有 NVIDIA GPU 时使用 CUDA |

完整说明见 [SKILL.md](SKILL.md)；实测参数和踩坑记录见 [references/case-38-photos.md](references/case-38-photos.md)。

## 注意事项

- `yolo11n` 对这批远摄小目标容易漏检，或把树枝误检成鸟，因此默认用 `yolo11x`。
- 裁剪只做中心 16:9 裁剪与缩放，不做扩图；竖图或失焦原图的限制不会因裁剪消失。
- 原始文件不会被修改。
