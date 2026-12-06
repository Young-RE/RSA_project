"""成员C: 定位线数据集 —— 单帧 T 帧 + 可选物理先验通道(时域差分/空间梯度)。

数据口径与检测线完全一致(out/yolo_ir 的按台风划分):
- tclnet 模式: 1 通道输入 = T 帧红外图(与 A 的 YOLO 训练输入同源)
- physics 模式: 3 通道输入 = [T 帧, 时域差分 (T - T-Δ), 空间梯度 |∇T|]
  物理先验思想(Wang 2024 思路的简化): 云系的时间变化与空间纹理携带
  与中心位置相关的物理信息, 作为额外通道输入网络。

时域差分来自多帧序列(dataset/Multiple_frames_6h, [T, T-Δ, ..., T-6Δ]),
已核实与单帧图像 stem 一一对应。
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_utils import DATA_ROOT, OUT_ROOT, SIZE, load_yolo_centers

# 差分/梯度通道的归一化尺度(在训练集上统计得到, 见 main 的 --dump-stats)
DIFF_SCALE = 0.05   # |T - T-Δ| 的 ~2σ 量级
GRAD_SCALE = 0.02   # |∇T| 的 ~2σ 量级


def sobel_magnitude(img: np.ndarray) -> np.ndarray:
    """中心差分近似的梯度幅值(|∇T|), 边缘置 0。"""
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2
    gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
    return np.hypot(gx, gy)


class LocDataset(Dataset):
    """定位数据集。

    参数:
        split:     train/val/test, 图像来自 out/yolo_ir(与检测线同划分)
        physics:   False → 1 通道 T 帧(TCLNet 式); True → 3 通道物理增强输入
        sigma:     高斯热图标准差(像素)
        seed:      增强随机种子
    """

    def __init__(self, split: str = "train", physics: bool = False,
                 sigma: float = 4.0, seed: int = 42, limit: int | None = None,
                 size: int = SIZE):
        self.split = split
        self.physics = physics
        self.sigma = sigma
        self.size = size
        self.rng = random.Random(seed)

        img_dir = OUT_ROOT / "yolo_ir" / split / "images"
        self.imgs = sorted(img_dir.glob("*.png"))
        if limit:  # 冒烟测试用
            self.imgs = self.imgs[:limit]
        if not self.imgs:
            raise FileNotFoundError(f"没有图像: {img_dir} (先跑 prepare_yolo_dataset.py)")

        # stem → 多帧 npy 索引(physics 模式取 T-Δ 帧用; 已核实 stem 一一对应)
        self.npy_by_stem: dict[str, Path] = {}
        if physics:
            for src_split in ("train", "test"):
                for p in (DATA_ROOT / "Multiple_frames_6h" / src_split / "images").glob("*.npy"):
                    self.npy_by_stem[p.stem] = p

        # val 划分的图像实际来自 single_frame/train, 中心点标签按原划分找
        self._center_split = "train" if split == "val" else split  # val 图像来自 single_frame/train
        # 预计算缓存(prepare_loc_cache.py 构建; 命中则跳过逐样本高斯/差分计算)
        self.cache_dir = OUT_ROOT / "loc_cache" / ("physics" if physics else "tclnet") / split

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx: int):
        img_path = self.imgs[idx]

        cache_file = self.cache_dir / (img_path.stem + ".npz")
        if cache_file.exists() and self.size == SIZE:   # 非 640 分辨率走在线生成(热图按目标分辨率的高斯)
            z = np.load(cache_file)
            x, heat = z["x"], z["heat"]
        else:
            t_frame = np.asarray(Image.open(img_path), dtype=np.float32) / 255.0  # (640,640) [0,1]
            if self.physics:
                npy = self.npy_by_stem.get(img_path.stem)
                if npy is None:
                    raise FileNotFoundError(f"找不到多帧序列: {img_path.stem}")
                seq = np.load(npy)                   # (7, 640, 640)
                t_prev = seq[1]                      # T-Δ 帧
                diff = np.clip(t_frame - t_prev, -DIFF_SCALE, DIFF_SCALE) / DIFF_SCALE  # [-1,1]
                grad = np.clip(sobel_magnitude(t_frame), 0, GRAD_SCALE) / GRAD_SCALE    # [0,1]
                x = np.stack([t_frame, diff, grad], axis=0)                             # (3,640,640)
            else:
                x = t_frame[None]                    # (1,640,640)
            # ---- 中心点标签 → 高斯热图 ----
            clbl = (DATA_ROOT / "single_frame" / "ir" / self._center_split
                    / "labels" / "TD_center" / "yolo" / (img_path.stem + ".txt"))
            centers = load_yolo_centers(clbl) if clbl.exists() else []
            heat = self._gauss_heatmap([(cx * self.size, cy * self.size) for cx, cy in centers])

        # ---- 分辨率调整(640 → size, 双线性; 热图峰值位置同步缩放) ----
        if self.size != SIZE:
            x = torch.nn.functional.interpolate(
                torch.from_numpy(x).unsqueeze(0), size=(self.size, self.size),
                mode="bilinear", align_corners=False).squeeze(0).numpy()
            heat = torch.nn.functional.interpolate(
                torch.from_numpy(heat).unsqueeze(0).unsqueeze(0),
                size=(self.size, self.size), mode="bilinear",
                align_corners=False).squeeze().numpy()

        # ---- 空间增强(图像与热图同步翻转/旋转) ----
        if self.split == "train":
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=2).copy()        # 水平翻转
                heat = np.flip(heat, axis=1).copy()
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=1).copy()        # 垂直翻转
                heat = np.flip(heat, axis=0).copy()
            k = self.rng.choice([0, 1, 2, 3])
            if k:
                x = np.rot90(x, k=k, axes=(1, 2)).copy()
                heat = np.rot90(heat, k=k).copy()

        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(heat[None])

    def _gauss_heatmap(self, centers_px: list[tuple[float, float]]) -> np.ndarray:
        heat = np.zeros((self.size, self.size), dtype=np.float32)
        if not centers_px:
            return heat
        yy, xx = np.mgrid[0:self.size, 0:self.size].astype(np.float32)
        denom = np.float32(2.0 * self.sigma ** 2)   # 显式 float32, 避免 np.exp 提升为 float64
        for cx, cy in centers_px:
            g = np.exp(-((xx - np.float32(cx)) ** 2 + (yy - np.float32(cy)) ** 2) / denom)
            heat = np.maximum(heat, g)
        return heat


def dump_physics_stats() -> None:
    """统计训练集上差分/梯度通道的分布, 校准 DIFF_SCALE / GRAD_SCALE。"""
    diffs, grads = [], []
    for img in sorted((OUT_ROOT / "yolo_ir" / "train" / "images").glob("*.png")):
        t_frame = np.asarray(Image.open(img), dtype=np.float32) / 255.0
        npy_path = None
        for src_split in ("train", "test"):
            p = DATA_ROOT / "Multiple_frames_6h" / src_split / "images" / (img.stem + ".npy")
            if p.exists():
                npy_path = p
                break
        if npy_path is None:
            continue
        seq = np.load(npy_path)
        d = t_frame - seq[1]
        diffs.append(d)
        grads.append(sobel_magnitude(t_frame))
    diff_all = np.concatenate([d.ravel() for d in diffs])
    grad_all = np.concatenate([g.ravel() for g in grads])
    print(f"train 集物理通道统计(n={len(diffs)}):")
    print(f"  |T-T-Δ|: mean={np.abs(diff_all).mean():.4f} std={diff_all.std():.4f} "
          f"p95={np.percentile(np.abs(diff_all), 95):.4f} 建议 DIFF_SCALE≈{diff_all.std() * 2:.4f}")
    print(f"  |∇T|   : mean={grad_all.mean():.4f} p95={np.percentile(grad_all, 95):.4f} "
          f"建议 GRAD_SCALE≈{grad_all.mean() * 3:.4f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-stats", action="store_true", help="统计物理通道分布, 校准归一化尺度")
    args = ap.parse_args()
    if args.dump_stats:
        dump_physics_stats()
    else:
        # 自测: 两种模式各取 2 个样本检查形状与值域
        for physics in (False, True):
            ds = LocDataset("train", physics=physics, limit=2)
            x, heat = ds[0]
            print(f"physics={physics}: x {tuple(x.shape)} [{x.min():.2f},{x.max():.2f}] "
                  f"heat {tuple(heat.shape)} 峰值 {heat.max():.3f}")
            assert x.shape[0] == (3 if physics else 1) and heat.shape == (1, 640, 640)
        print("数据集自测通过 [OK]")
