"""成员C: 中心点标签 → 高斯 heatmap 批量转换工具。

heatmap 回归(定位线模型)的训练目标, 全组定位任务共用口径:
一个中心点 (cx, cy) 对应一张以它为中心的高斯热图, 多个中心点取逐像素最大值。
预测时对热图取 argmax 即为定位结果(与 TCLNet 式方法一致)。

用法:
    python src/heatmap_tool.py --split train            # 转换训练集中心点标签
    python src/heatmap_tool.py --split test --sigma 4   # 自定义高斯半径
    python src/heatmap_tool.py --split test --show 0    # 同时画示例图(图+热图叠加)

输出:
    out/heatmaps/{split}/{stem}.npy   高斯热图 (640, 640) float32
    out/heatmaps/sample_{stem}.png   示例叠加图(--show 时)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import plot_setup  # noqa: F401  中文字体设置
import matplotlib.pyplot as plt

from data_utils import (DATA_ROOT, OUT_ROOT, SIZE, list_ir_images, load_ir_image,
                        load_yolo_centers)
from eval_metrics import centers_to_heatmap

SPLIT_DIR = {"train": "train", "val": "val", "test": "test"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--sigma", type=float, default=4.0,
                    help="高斯热图标准差(像素); bbox 中位宽约 45px, sigma=4 峰值定位足够")
    ap.add_argument("--show", type=int, default=None, help="画第 N 张图的叠加示例")
    args = ap.parse_args()

    # A 的台风划分数据集(out/yolo_ir)为定位线的数据来源, 与检测线完全同口径
    img_dir = OUT_ROOT / "yolo_ir" / SPLIT_DIR[args.split] / "images"
    imgs = sorted(img_dir.glob("*.png"))
    if not imgs:
        sys.exit(f"没有图像: {img_dir}\n请先运行: python src/prepare_yolo_dataset.py")

    out_dir = OUT_ROOT / "heatmaps" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    n_done, n_empty = 0, 0
    for img in imgs:
        # 中心点标签: dataset/single_frame/ir/{split}/labels/TD_center/yolo/<同名>.txt
        # (out/yolo_ir/val 的图像来自 single_frame train, 标签路径按原划分取)
        src_split = "train" if args.split == "val" else args.split
        clbl = (DATA_ROOT / "single_frame" / "ir" / src_split
                / "labels" / "TD_center" / "yolo" / (img.stem + ".txt"))
        if not clbl.exists():
            n_empty += 1
            continue
        centers = load_yolo_centers(clbl)
        # 归一化 → 像素坐标
        heat = centers_to_heatmap([(cx * SIZE, cy * SIZE) for cx, cy in centers],
                                  size=SIZE, sigma=args.sigma)
        np.save(out_dir / (img.stem + ".npy"), heat)
        n_done += 1

        if args.show is not None and n_done - 1 == args.show:
            _plot_sample(img, heat, out_dir)

    print(f"完成: {n_done} 张热图 → {out_dir}(sigma={args.sigma}, 空标签 {n_empty} 张)")


def _plot_sample(img: Path, heat: np.ndarray, out_dir: Path) -> None:
    """示例图: 原图 + 热图 + 叠加, 确认标签转换正确。"""
    ir = load_ir_image(img)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    axes[0].imshow(ir, cmap="gray")
    axes[0].set_title("红外图 (T 帧)")
    axes[1].imshow(heat, cmap="inferno")
    axes[1].set_title("高斯 heatmap 标签")
    axes[2].imshow(ir, cmap="gray")
    axes[2].imshow(heat, cmap="inferno", alpha=0.55)
    axes[2].set_title("叠加显示")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{img.stem}\n中心点标签 → 高斯热图(sigma=4px, argmax 即定位真值)", fontsize=10)
    fig.tight_layout()
    p = out_dir / f"sample_{img.stem}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"示例图已保存: {p}")


if __name__ == "__main__":
    main()
