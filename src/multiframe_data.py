"""成员D: 多帧时序数据管线 —— 序列读取 + 台风划分 + 时序数据增强。

划分口径与成员A 完全一致: 从 out/yolo_ir 的按台风划分派生
(train 666 / val 190 / test 121 个序列, seed=42)。
注意: dataset/Multiple_frames_6h 自带的 train/val 划分有 15 个台风重叠(泄漏),
训练时序模型一律用本模块的划分, 不要直接用原始目录的 val。

序列约定: npy 形状 (7, 640, 640) float32, 时间排列 [T, T-Δ, T-2Δ, ..., T-6Δ],
第 0 帧(T 帧)与单帧 PNG 一致(已核实), 标签(TD_bbox/TD_center)锚定在 T 帧。
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data_utils import DATA_ROOT, OUT_ROOT, SIZE, load_yolo_bboxes, load_yolo_centers

HOURS = 6   # 主实验用 6h 间隔序列


def val_typhoon_set() -> set[str]:
    """成员A 的验证集台风名单(由 out/yolo_ir/val 派生, seed=42 的 20% 台风划分)。"""
    from prepare_yolo_dataset import typhoon_key
    return {typhoon_key(p.stem) for p in (OUT_ROOT / "yolo_ir" / "val" / "images").glob("*.png")}


def list_sequences_by_split(split: str) -> list[Path]:
    """按成员A 口径的台风划分返回序列路径(train/val/test)。"""
    from prepare_yolo_dataset import typhoon_key
    if split == "test":
        return sorted((DATA_ROOT / f"Multiple_frames_{HOURS}h" / "test" / "images").glob("*.npy"))
    # train 目录含全部 856 个序列, 按台风切出 train/val
    all_seq = sorted((DATA_ROOT / f"Multiple_frames_{HOURS}h" / "train" / "images").glob("*.npy"))
    vals = val_typhoon_set()
    out = [p for p in all_seq if typhoon_key(p.stem) in vals] if split == "val" else \
          [p for p in all_seq if typhoon_key(p.stem) not in vals]
    return out


def load_sequence(path: Path) -> np.ndarray:
    """读取 (7, 640, 640) float32 序列, 值域约 [0, 0.85](与单帧 PNG/255 同尺度)。"""
    return np.load(path)


class SeqDataset(Dataset):
    """多帧序列数据集(时序模型共用)。

    返回:
        seq:  (T, 1, 640, 640) float32, T 帧在前
        center: (2,) 或空 tensor —— T 帧中心点像素坐标(定位任务)
        bboxes: (N, 4) x1y1x2y2 像素框(检测任务, 无目标时为空)

    增强(仅 train): 水平/垂直翻转、90° 旋转, 全部帧与标签同步变换。
    """

    def __init__(self, split: str = "train", target: str = "center",
                 seed: int = 42, limit: int | None = None):
        assert target in ("center", "bbox")
        self.split = split
        self.target = target
        self.rng = random.Random(seed)
        self.seqs = list_sequences_by_split(split)
        if limit:
            self.seqs = self.seqs[:limit]
        if not self.seqs:
            raise FileNotFoundError(f"{split} 划分下没有多帧序列")
        self._label_split = "test" if split == "test" else "train"

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq_path = self.seqs[idx]
        seq = load_sequence(seq_path)                    # (7, 640, 640) float32
        frames = seq[:, None]                            # (7, 1, 640, 640)

        label_path = (DATA_ROOT / f"Multiple_frames_{HOURS}h" / self._label_split
                      / "labels" / f"TD_{self.target}" / "yolo" / (seq_path.stem + ".txt"))
        if self.target == "center":
            cts = load_yolo_centers(label_path) if label_path.exists() else []
            center = np.array([cts[0][0] * SIZE, cts[0][1] * SIZE], dtype=np.float32) if cts else np.zeros(2, dtype=np.float32)
            target = center
        else:
            boxes = load_yolo_bboxes(label_path) if label_path.exists() else []
            target = np.array([self._box_px(cx, cy, w, h)
                               for _c, cx, cy, w, h in boxes], dtype=np.float32)

        if self.split == "train":
            frames, target = self._augment(frames, target)

        return torch.from_numpy(np.ascontiguousarray(frames)), \
            torch.from_numpy(np.ascontiguousarray(target))

    @staticmethod
    def _box_px(cx, cy, w, h):
        x1, y1 = (cx - w / 2) * SIZE, (cy - h / 2) * SIZE
        return x1, y1, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE

    def _augment(self, frames: np.ndarray, target: np.ndarray):
        """空间增强, 帧(7,1,H,W)与标签同步; 时间轴不反转(标签锚定 T 帧)。"""
        if self.rng.random() < 0.5:
            frames = np.flip(frames, axis=3)
            target = self._flip_target(target, axis=0)
        if self.rng.random() < 0.5:
            frames = np.flip(frames, axis=2)
            target = self._flip_target(target, axis=1)
        k = self.rng.choice([0, 1, 2, 3])
        if k:
            frames = np.rot90(frames, k=k, axes=(2, 3))
            target = self._rot_target(target, k)
        return np.ascontiguousarray(frames), np.ascontiguousarray(target)

    def _flip_target(self, t: np.ndarray, axis: int):
        if self.target == "center":
            c = t.copy()
            c[axis] = SIZE - c[axis]
            return c
        b = t.copy()                                    # (N,4) x1y1x2y2
        if axis == 0:                                   # 水平翻转
            x1, x2 = SIZE - b[:, 2], SIZE - b[:, 0]
            b[:, 0], b[:, 2] = x1, x2
        else:
            y1, y2 = SIZE - b[:, 3], SIZE - b[:, 1]
            b[:, 1], b[:, 3] = y1, y2
        return b

    def _rot_target(self, t: np.ndarray, k: int):
        for _ in range(k):
            if self.target == "center":
                t = np.array([SIZE - t[1], t[0]], dtype=t.dtype)
            else:
                x1, y1, x2, y2 = t[:, 0].copy(), t[:, 1].copy(), t[:, 2].copy(), t[:, 3].copy()
                t[:, 0], t[:, 1], t[:, 2], t[:, 3] = SIZE - y2, x1, SIZE - y1, x2
        return t


if __name__ == "__main__":
    # 自测: 划分数量与成员A 口径一致, 样本形状/标签合理
    for split in ("train", "val", "test"):
        ds = SeqDataset(split, target="center", limit=8)
        print(f"{split}: 共 {len(SeqDataset(split))} 个序列")
        frames, center = ds[0]
        print(f"  样本: frames {tuple(frames.shape)} [{frames.min():.2f},{frames.max():.2f}], "
              f"center {center.tolist()}")
        assert frames.shape == (7, 1, 640, 640)
    ds = SeqDataset("train", target="bbox", limit=8)
    frames, boxes = ds[0]
    print(f"bbox 模式: boxes {tuple(boxes.shape)} (N,4)")
    assert boxes.ndim == 2 and boxes.shape[-1] == 4
    print("多帧管线自测通过 [OK]")
