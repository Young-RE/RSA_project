"""成员C: 定位线数据缓存构建 —— 预计算每张图的输入通道与高斯热图。

目的: 训练时省去逐样本的高斯热图生成(~100ms/样本)与物理通道计算(~60ms),
速度瓶颈从数据加载转移到 GPU。缓存与增强解耦: 增强仍在加载时在线做。

用法:
    python src/prepare_loc_cache.py --model tclnet --split train
    python src/prepare_loc_cache.py --model physics --split train
    python src/prepare_loc_cache.py --model physics --all          # 三划分一次构建

输出: out/loc_cache/<model>/<split>/{stem}.npz  (字段: x, heat)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from data_utils import DATA_ROOT, OUT_ROOT, SIZE, load_yolo_centers
from loc_data import DIFF_SCALE, GRAD_SCALE, sobel_magnitude


def gauss_heatmap(centers_px, sigma: float = 4.0) -> np.ndarray:
    heat = np.zeros((SIZE, SIZE), dtype=np.float32)
    if not centers_px:
        return heat
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    denom = np.float32(2.0 * sigma ** 2)
    for cx, cy in centers_px:
        g = np.exp(-((xx - np.float32(cx)) ** 2 + (yy - np.float32(cy)) ** 2) / denom)
        heat = np.maximum(heat, g)
    return heat


def build_split(model: str, split: str, size: int = 640) -> None:
    import torch
    from PIL import Image
    img_dir = OUT_ROOT / "yolo_ir" / split / "images"
    imgs = sorted(img_dir.glob("*.png"))
    if not imgs:
        sys.exit(f"没有图像: {img_dir}")

    # physics 模式需要多帧序列索引(T-Δ 帧)
    npy_by_stem = {}
    if model == "physics":
        for src_split in ("train", "test"):
            for p in (DATA_ROOT / "Multiple_frames_6h" / src_split / "images").glob("*.npy"):
                npy_by_stem[p.stem] = p

    center_split = "train" if split == "val" else split  # val 图像来自 single_frame/train
    out_dir = OUT_ROOT / "loc_cache" / model / f"s{size}" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img in imgs:
        frame = np.asarray(Image.open(img), dtype=np.float32) / 255.0
        if model == "tclnet":
            x = frame[None]
        else:
            seq = np.load(npy_by_stem[img.stem])
            diff = np.clip(frame - seq[1], -DIFF_SCALE, DIFF_SCALE) / DIFF_SCALE
            grad = np.clip(sobel_magnitude(frame), 0, GRAD_SCALE) / GRAD_SCALE
            x = np.stack([frame, diff, grad])
        clbl = (DATA_ROOT / "single_frame" / "ir" / center_split
                / "labels" / "TD_center" / "yolo" / (img.stem + ".txt"))
        centers = load_yolo_centers(clbl) if clbl.exists() else []
        heat = gauss_heatmap([(cx * size, cy * size) for cx, cy in centers])
        if size != 640:
            x = torch.nn.functional.interpolate(
                torch.from_numpy(x).unsqueeze(0), size=(size, size),
                mode="bilinear", align_corners=False).squeeze(0).numpy()
            heat = torch.nn.functional.interpolate(
                torch.from_numpy(heat).unsqueeze(0).unsqueeze(0), size=(size, size),
                mode="bilinear", align_corners=False).squeeze().numpy()
        np.savez(out_dir / (img.stem + ".npz"), x=x, heat=heat)
        n += 1
    print(f"{model}/s{size}/{split}: {n} 个缓存 → {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="tclnet", choices=["tclnet", "physics"])
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--size", type=int, default=640, help="缓存分辨率(320 训练时用 320)")
    ap.add_argument("--all", action="store_true", help="train/val/test 一次构建")
    args = ap.parse_args()
    splits = ("train", "val", "test") if args.all else (args.split,)
    for s in splits:
        build_split(args.model, s, args.size)


if __name__ == "__main__":
    main()
