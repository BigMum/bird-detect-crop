#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 YOLO11 检测鸟，并按 16:9 批量裁剪。

默认: YOLO11x + 3840 推理尺寸 + 16:9 输出 1920x1080。
小目标(远摄照片中很小的鸟)用高分辨率推理 + yolo11x 更稳；
若电脑较慢可用 --model yolo11s.pt --imgsz 2560。

用法:
    python bird_crop_16x9.py --input "C:\\Users\\Admin\\Desktop\\自动观鸟"

输出:
    默认写到输入目录同级的 "<目录名>_16x9" 文件夹，包含:
      - 每张图一张 16:9 裁图
      - report.json (检测框、裁剪框、置信度)
      - contact_sheet.jpg (结果预览拼图)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps

SUPPORTED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
ASPECT = 16.0 / 9.0


def log(msg: str) -> None:
    print(msg, flush=True)


def bird_class_ids(model) -> list[int]:
    ids = [int(k) for k, v in model.names.items() if str(v).lower() == "bird"]
    if not ids:
        raise SystemExit("模型类别里没有 'bird'，无法检测。")
    return ids


def resolve_model(model_arg: str) -> str:
    """按 显式路径 -> 环境变量目录 -> 本地缓存目录 -> 交给 Ultralytics 自动下载 的顺序解析权重。"""
    p = Path(model_arg).expanduser()
    if p.is_file():
        return str(p)

    dirs: list[Path] = []
    if os.environ.get("BIRD_CROP_MODEL_DIR"):
        dirs.append(Path(os.environ["BIRD_CROP_MODEL_DIR"]).expanduser())
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        dirs.append(Path(local_appdata) / "bird-detect-crop" / "models")
    dirs.append(Path.home() / ".cache" / "bird-detect-crop" / "models")
    for d in dirs:
        cand = d / p.name
        if cand.is_file():
            return str(cand)
    return model_arg


def detect(model, image: Image.Image, imgsz: int, conf: float, bird_ids: list[int],
           device: str = "cpu") -> list[dict]:
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        classes=bird_ids,
        device=device,
        verbose=False,
    )
    boxes: list[dict] = []
    if not results:
        return boxes
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return boxes
    img_area = float(image.width * image.height)
    xyxy = r.boxes.xyxy.cpu().numpy()
    cf = r.boxes.conf.cpu().numpy()
    for (x0, y0, x1, y1), c in zip(xyxy, cf):
        b = {"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1),
             "conf": float(c)}
        b["area"] = max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])
        b["area_pct"] = b["area"] / img_area * 100.0
        boxes.append(b)
    boxes.sort(key=lambda b: b["conf"], reverse=True)
    return boxes


def compute_crop(
    img_w: int,
    img_h: int,
    boxes: list[dict],
    subject_height: float,
    subject_width: float,
) -> tuple[float, float, float, float]:
    """根据鸟的包围盒求一个 16:9 裁剪区域 (left, top, right, bottom)。"""
    bx0 = min(b["x0"] for b in boxes)
    by0 = min(b["y0"] for b in boxes)
    bx1 = max(b["x1"] for b in boxes)
    by1 = max(b["y1"] for b in boxes)
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)

    # 同时满足: 鸟高占比、鸟宽占比
    crop_h = max(bh / subject_height, (bw / subject_width) / ASPECT)
    crop_w = crop_h * ASPECT

    # 不超过原图
    scale = min(1.0, img_w / crop_w, img_h / crop_h)
    crop_w *= scale
    crop_h *= scale

    cx = (bx0 + bx1) / 2.0
    cy = (by0 + by1) / 2.0
    left = cx - crop_w / 2.0
    top = cy - crop_h / 2.0
    left = min(max(left, 0.0), img_w - crop_w)
    top = min(max(top, 0.0), img_h - crop_h)
    return left, top, left + crop_w, top + crop_h


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_contact_sheet(items: list[tuple[str, Path]], out_path: Path) -> None:
    if not items:
        return
    cols = 4
    thumb_w, thumb_h, label_h = 640, 360, 34
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = load_font(20)
    for i, (label, path) in enumerate(items):
        r, c = divmod(i, cols)
        x = c * thumb_w
        y = r * (thumb_h + label_h)
        try:
            with Image.open(path) as im:
                thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.LANCZOS)
            sheet.paste(thumb, (x, y))
        except Exception as e:  # noqa: BLE001
            draw.text((x + 8, y + 8), f"ERR {e}", fill=(255, 80, 80), font=font)
        draw.text((x + 8, y + thumb_h + 6), label, fill=(235, 235, 235), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88, optimize=True)


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for p in sorted(root.glob(pattern)):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO11 鸟类检测 + 16:9 批量裁剪")
    ap.add_argument("--input", required=True, help="图片目录")
    ap.add_argument("--output", default=None, help="输出目录（默认 输入目录名_16x9）")
    ap.add_argument("--model", default="yolo11x.pt", help="YOLO 权重，默认 yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=3840,
                    help="推理尺寸，默认 3840（远摄小目标需要高分辨率）")
    ap.add_argument("--conf", type=float, default=0.10, help="置信度阈值，默认 0.10")
    ap.add_argument("--device", default="cpu",
                    help="推理设备，默认 cpu；有 NVIDIA GPU 时可填 0 或 cuda:0")
    ap.add_argument("--min-area-pct", type=float, default=0.2,
                    help="鸟框面积占全图的最小百分比，默认 0.2，用于滤掉花芽/枝节等小误检")
    ap.add_argument("--mode", choices=["main", "union", "each"], default="main",
                    help="main=置信度最高的一只；union=所有鸟的并集；each=每只鸟各出一张")
    ap.add_argument("--subject-height", type=float, default=0.60,
                    help="鸟高度占裁剪高度的目标比例，默认 0.60")
    ap.add_argument("--subject-width", type=float, default=0.88,
                    help="鸟宽度占裁剪宽度的上限比例，默认 0.88")
    ap.add_argument("--target-height", type=int, default=1080,
                    help="输出高度，宽度自动 16:9，默认 1080 (1920x1080)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG 质量，默认 95")
    ap.add_argument("--recursive", action="store_true", help="递归子目录")
    ap.add_argument("--no-contact-sheet", action="store_true", help="不生成预览拼图")
    args = ap.parse_args()

    in_dir = Path(args.input).expanduser().resolve()
    if not in_dir.is_dir():
        log(f"输入目录不存在: {in_dir}")
        return 2
    out_dir = Path(args.output).expanduser().resolve() if args.output else \
        in_dir.parent / f"{in_dir.name}_16x9"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = list(iter_images(in_dir, args.recursive))
    if not files:
        log("没有找到支持的图片。")
        return 2

    log(f"输入: {in_dir}")
    log(f"输出: {out_dir}")
    log(f"图片数: {len(files)}，模型: {args.model}，设备: {args.device}，推理尺寸: {args.imgsz}")

    try:
        from ultralytics import YOLO
    except ImportError:
        log("缺少 ultralytics，请先运行: python -m pip install ultralytics")
        return 2

    model_path = resolve_model(args.model)
    log(f"权重: {model_path}")
    model = YOLO(model_path)
    bird_ids = bird_class_ids(model)
    target_h = max(2, int(round(args.target_height / 2.0)) * 2)
    target_w = int(round(target_h * ASPECT))
    min_area_pct = args.min_area_pct

    report: list[dict] = []
    sheet_items: list[tuple[str, Path]] = []
    t0 = time.time()
    done = 0
    skipped = 0

    for i, path in enumerate(files, 1):
        entry: dict = {"input": str(path), "status": "ok", "outputs": []}
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            img_w, img_h = image.size
            entry["size"] = [img_w, img_h]

            all_boxes = detect(model, image, args.imgsz, args.conf, bird_ids, args.device)
            entry["detections"] = all_boxes
            # 滤掉面积过小的误检（花芽、枝节、噪点等）
            boxes = [b for b in all_boxes if b["area_pct"] >= min_area_pct]
            entry["used_detections"] = [b for b in boxes]

            if not boxes:
                entry["status"] = "no_bird"
                skipped += 1
                log(f"[{i:02d}/{len(files)}] 未检出鸟，跳过: {path.name} "
                    f"(原始检测 {len(all_boxes)} 个)")
                report.append(entry)
                continue

            if args.mode == "main":
                groups = [boxes[:1]]
            elif args.mode == "union":
                groups = [boxes]
            else:  # each
                groups = [[b] for b in boxes]

            for gi, group in enumerate(groups, 1):
                suffix = "" if len(groups) == 1 else f"_bird{gi}"
                left, top, right, bottom = compute_crop(
                    img_w, img_h, group, args.subject_height, args.subject_width)
                out_path = out_dir / f"{path.stem}{suffix}.jpg"
                save_kwargs = dict(quality=args.quality, subsampling=0, optimize=True)
                icc = image.info.get("icc_profile")
                if icc:
                    save_kwargs["icc_profile"] = icc
                cropped = image.resize(
                    (target_w, target_h), Image.LANCZOS,
                    box=(left, top, right, bottom),
                )
                cropped.save(out_path, "JPEG", **save_kwargs)
                crop_info = {
                    "output": str(out_path),
                    "crop_box": [round(left, 1), round(top, 1),
                                 round(right, 1), round(bottom, 1)],
                    "conf": round(max(b["conf"] for b in group), 4),
                    "area_pct": round(sum(b["area_pct"] for b in group), 2),
                }
                entry["outputs"].append(crop_info)
                sheet_items.append(
                    (f"{path.stem}{suffix}  {crop_info['conf']:.2f}", out_path))
            done += 1
            log(f"[{i:02d}/{len(files)}] {path.name} -> {len(groups)} 张 "
                f"(有效检测 {len(boxes)} 只，主鸟置信度 {boxes[0]['conf']:.3f}，"
                f"面积 {boxes[0]['area_pct']:.2f}%)")
        except Exception as e:  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = repr(e)
            skipped += 1
            log(f"[{i:02d}/{len(files)}] 处理失败 {path.name}: {e!r}")
        report.append(entry)

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = out_dir / "README.txt"
    readme.write_text(
        "\n".join([
            "鸟类 16:9 裁剪结果",
            "==================",
            "",
            f"输入目录: {in_dir}",
            f"图片数量: {len(files)}，成功: {done}，跳过/失败: {skipped}",
            f"权重: {model_path}",
            f"推理尺寸: {args.imgsz}，设备: {args.device}，置信度阈值: {args.conf}",
            f"最小鸟框面积占比: {min_area_pct}%",
            f"模式: {args.mode}（main=主鸟，union=全部鸟并集，each=每只鸟一张）",
            f"输出尺寸: {target_w}x{target_h}",
            f"鸟高占裁剪高度: {args.subject_height}，鸟宽上限: {args.subject_width}",
            "",
            "文件说明:",
            "- *.jpg: 16:9 裁图，与原图同名",
            "- contact_sheet.jpg: 预览拼图",
            "- report.json: 检测框、选中框、裁剪框与置信度",
            "",
            "重新运行:",
            f'python "{Path(__file__).resolve()}" --input "{in_dir}" --model "{model_path}" '
            f"--imgsz {args.imgsz} --mode {args.mode} "
            f"--subject-height {args.subject_height} --target-height {target_h}",
            "",
        ]),
        encoding="utf-8",
    )

    if not args.no_contact_sheet:
        try:
            build_contact_sheet(sheet_items, out_dir / "contact_sheet.jpg")
        except Exception as e:  # noqa: BLE001
            log(f"生成预览拼图失败（不影响裁图）: {e!r}")

    log("")
    log(f"完成：{done} 张成功，{skipped} 张跳过/失败，用时 {time.time() - t0:.1f}s")
    log(f"结果目录: {out_dir}")
    if skipped:
        log("跳过的图片见 report.json 中 status=no_bird 或 error 的条目。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
