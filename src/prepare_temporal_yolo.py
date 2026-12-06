"""成员D: 时序增强 YOLOv8 的输入合成 —— 把 7 帧序列合成 3 通道图, 完全复用成员A 框架。

思路(创新点, 报告 D 章):
- 单帧 YOLO 只看到 T 帧灰度图; 本模型给网络 3 通道时序输入, 让 backbone
  直接从输入层获得多帧上下文, 无需改动网络结构即可加载全部预训练权重。
- 三种合成方式:
    frames: [T, T-Δ, T-2Δ]     三帧原始红外(主实验)
    tcopy : [T, T, T]          同协议对照(与 A 的单帧输入等价, 用于干净归因
                               "时序信息增益" 而非 "3 通道表示差异")
    diff  : [T, |T-T-Δ|', |T-Δ-T-2Δ|']   T 帧 + 时域差分通道(物理先验版)

划分与成员A 完全一致(out/yolo_ir 的按台风划分, train 666/val 190/test 121),
标签直接复制。训练直接调用: python src/train_member_a_yolo.py --model weights/yolo11n.pt
--data out/yolo_ir_temporal_frames/data.yaml --epochs 100 --name temporal_yolo11_frames_e100

用法:
    python src/prepare_temporal_yolo.py --mode frames
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from data_utils import DATA_ROOT, OUT_ROOT, SIZE

DIFF_CLIP = 0.1   # 时域差分的归一化尺度(|Δ|≈0.05 量级, 裁到 ±0.1 后映射 [0,1])


def build_npy_index() -> dict[str, Path]:
    """stem → 多帧 npy 路径(train + test 目录, 已核实与单帧 stem 一一对应)。"""
    idx: dict[str, Path] = {}
    for src_split in ("train", "test"):
        for p in (DATA_ROOT / "Multiple_frames_6h" / src_split / "images").glob("*.npy"):
            idx[p.stem] = p
    return idx


def compose(seq: np.ndarray, mode: str) -> np.ndarray:
    """(7,640,640) 序列 → (640,640,3) uint8 合成图。"""
    t, t1, t2 = seq[0], seq[1], seq[2]
    if mode == "frames":
        ch = [t, t1, t2]
    elif mode == "tcopy":
        ch = [t, t, t]
    elif mode == "diff":
        d1 = np.clip(t - t1, -DIFF_CLIP, DIFF_CLIP) / DIFF_CLIP * 0.5 + 0.5
        d2 = np.clip(t1 - t2, -DIFF_CLIP, DIFF_CLIP) / DIFF_CLIP * 0.5 + 0.5
        ch = [t, d1, d2]
    else:
        raise ValueError(mode)
    rgb = np.stack(ch, axis=-1)                      # (640,640,3) [0,~0.85] 或 [0,1]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="frames", choices=["frames", "tcopy", "diff"])
    args = ap.parse_args()

    out_root = OUT_ROOT / f"yolo_ir_temporal_{args.mode}"
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)

    npy_idx = build_npy_index()
    print(f"多帧序列索引: {len(npy_idx)} 个")

    src = OUT_ROOT / "yolo_ir"
    counts = {}
    for split in ("train", "val", "test"):
        n = 0
        for img in sorted((src / split / "images").glob("*.png")):
            npy = npy_idx.get(img.stem)
            if npy is None:
                sys.exit(f"找不到序列: {img.stem}")
            rgb = compose(np.load(npy), args.mode)
            Image.fromarray(rgb, mode="RGB").save(out_root / split / "images" / img.name)
            shutil.copy2(src / split / "labels" / (img.stem + ".txt"),
                         out_root / split / "labels" / (img.stem + ".txt"))
            n += 1
        counts[split] = n
    print(f"合成完成: train={counts['train']}, val={counts['val']}, test={counts['test']}")

    (out_root / "data.yaml").write_text(
        f"path: {out_root.as_posix()}\ntrain: train\nval: val\ntest: test\n"
        f"nc: 1\nnames:\n  0: TD\n", encoding="utf-8")
    print(f"数据集配置: {out_root / 'data.yaml'}")
    print(f"训练: python src/train_member_a_yolo.py --model weights/yolo11n.pt "
          f"--data {out_root.as_posix()}/data.yaml --epochs 100 --name temporal_yolo11_{args.mode}_e100")


if __name__ == "__main__":
    main()
