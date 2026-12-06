"""成员D: ConvLSTM 时序定位基线 —— 多帧动态线第一个模型。

设计(报告 D 章素材):
- 输入 7 帧序列 [T, T-Δ, ..., T-6Δ](6h 间隔), 标签锚定 T 帧中心点;
- 编码器逐帧共享: 640 → 160 → 80 的两级卷积, 得到逐帧特征图;
- ConvLSTM 在 80×80 特征空间沿时间轴传播 7 步, 融合时序动态;
- 解码器上采样到 320×320 输出高斯热图, argmax ×2 即中心点像素坐标;
- 与成员C 的单帧 TCLNet 式基线直接可比(同为 heatmap 回归 + argmax 定位,
  统一口径 eval_metrics.center_errors, 差异只在"是否用多帧时序信息")。

用法:
    python src/train_convlstm_loc.py --epochs 100
    python src/train_convlstm_loc.py --smoke

输出:
    runs/loc/convlstm_loc_e<epochs>/best.pt + curves.png
    out/eval/convlstm_loc_e<epochs>_loc_metrics.json(供成员C汇总)
    out/eval/convlstm_loc_e<epochs>_loc_examples.png
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import plot_setup  # noqa: F401  中文字体设置
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_utils import DEG_PER_PIX, OUT_ROOT, PROJECT_ROOT, SIZE
from eval_metrics import center_errors
from loc_models import heatmap_focal_loss as focal_loss
from multiframe_data import SeqDataset

SEED = 42
HEAT_SIZE = 320   # 输出热图分辨率(2px 量化, = 0.22°)


class ConvLSTMCell(nn.Module):
    """标准 ConvLSTM 单元: 输入门/遗忘门/细胞/输出门, 卷积代替全连接。"""

    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, k, padding=k // 2, bias=True)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c2 = f * c + i * g
        h2 = o * torch.tanh(c2)
        return h2, (h2, c2)


class ConvLSTMLocNet(nn.Module):
    """ConvLSTM 时序定位网络(heatmap 回归)。

    结构:
        stem:  Conv 1→32, k=4, s=4(640 → 160), 逐帧共享
        enc:   ConvBlock 32→64, k=3, s=2(160 → 80), 逐帧共享
        lstm:  ConvLSTM(64 hidden, k=3) 沿 7 帧传播
        dec:   Up(64→32, 160) + skip(stem) → Up(32→16, 320) → head 1×1 → 1×320×320
    """

    def __init__(self, in_ch: int = 1, hid_ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, stride=4, padding=0, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.enc = nn.Sequential(
            nn.Conv2d(32, hid_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hid_ch), nn.ReLU(inplace=True))
        self.lstm = ConvLSTMCell(hid_ch, hid_ch, k=3)
        self.dec = nn.Sequential(
            nn.Conv2d(hid_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.up1 = nn.Sequential(
            nn.Conv2d(32 + 32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        """x: (B, T, 1, 640, 640)"""
        b, t = x.shape[:2]
        # 逐帧共享编码(stem 结果复用为解码跳跃连接)
        stems = [self.stem(x[:, i]) for i in range(t)]              # 各 (B,32,160,160)
        feats = [self.enc(s) for s in stems]                        # 各 (B,64,80,80)
        skip = stems[0]
        # ConvLSTM 时序传播
        h = torch.zeros(b, self.lstm.hid_ch, 80, 80, device=x.device)
        c = torch.zeros_like(h)
        for i in range(t):
            h, (h, c) = self.lstm(feats[i], (h, c))
        # 解码
        d = self.dec(h)                                             # (B,32,80,80)
        d = nn.functional.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)
        d = self.up1(torch.cat([d, skip], dim=1))                   # (B,32,160,160)
        d = nn.functional.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)
        d = self.up2(d)                                             # (B,16,320,320)
        return self.head(d)                                         # (B,1,320,320)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def gauss_heat(centers: torch.Tensor, size: int = HEAT_SIZE, sigma: float = 4.0) -> torch.Tensor:
    """中心点(640 尺度像素) → 320×320 高斯热图(batch 内向量化)。

    sigma=4(320 尺度, 等效 640 尺度 8px): 过窄的热图(如 sigma=2)超出
    解码器的空间分辨率, 峰无法重建(与成员C 定位线同一教训)。
    """
    b = centers.shape[0]
    dev = centers.device
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float32, device=dev),
                            torch.arange(size, dtype=torch.float32, device=dev), indexing="ij")
    heat = torch.zeros(b, 1, size, size, device=dev)
    scale = size / SIZE
    for i in range(b):
        cx, cy = centers[i] * scale
        if cx == 0 and cy == 0:      # 空标签(中心在原点视为无效)
            continue
        g = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heat[i, 0] = g
    return heat


def train_one_epoch(model, loader, opt, device, scaler, use_amp):
    model.train()
    total, n = 0.0, 0
    for frames, center in loader:
        frames, center = frames.to(device), center.to(device)
        heat = gauss_heat(center).to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(frames)
            loss = focal_loss(pred, heat)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * frames.shape[0]
        n += frames.shape[0]
    return total / n


@torch.no_grad()
def evaluate_val(model, loader, device, use_amp) -> tuple[float, float]:
    """验证集: focal 损失 + argmax 中心距 MAE(px, 640 尺度)。按 MAE 选最优轮。"""
    model.eval()
    total, n = 0.0, 0
    errs = []
    for frames, center in loader:
        frames, center = frames.to(device), center.to(device)
        heat = gauss_heat(center).to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(frames)
            loss = focal_loss(pred, heat)
        total += loss.item() * frames.shape[0]
        n += frames.shape[0]
        for i in range(pred.shape[0]):
            py, px = torch.unravel_index(pred[i, 0].argmax(), (HEAT_SIZE, HEAT_SIZE))
            gy, gx = torch.unravel_index(heat[i, 0].argmax(), (HEAT_SIZE, HEAT_SIZE))
            errs.append(float(torch.hypot(px.float() - gx, py.float() - gy)) * SIZE / HEAT_SIZE)
    mae = float(np.mean(errs)) if errs else float("inf")
    return total / n, mae


@torch.no_grad()
def predict_centers(model, loader, device):
    """heatmap argmax(320 尺度) ×2 → 640 尺度像素坐标。"""
    model.eval()
    out = []
    for frames, _ in loader:
        pred = model(frames.to(device)).squeeze(1)
        for h in pred:
            idx = int(torch.argmax(h.view(-1)))
            y, x = idx // HEAT_SIZE, idx % HEAT_SIZE
            out.append([(float(x * SIZE / HEAT_SIZE), float(y * SIZE / HEAT_SIZE))])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="", help="留空自动选 cuda/cpu")
    ap.add_argument("--smoke", action="store_true", help="冒烟测试: 少量数据 2 epoch")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    epochs = 2 if args.smoke else args.epochs
    name = f"convlstm_loc_e{epochs}"
    run_dir = PROJECT_ROOT / "runs" / "loc" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_train = SeqDataset("train", target="center", seed=SEED, limit=24 if args.smoke else None)
    ds_val = SeqDataset("val", target="center", seed=SEED, limit=24 if args.smoke else None)
    ds_test = SeqDataset("test", target="center", seed=SEED)
    kw = dict(batch_size=args.batch, num_workers=0, pin_memory=device.type == "cuda")
    ld_train = DataLoader(ds_train, shuffle=True, **kw)
    ld_val = DataLoader(ds_val, **kw)
    ld_test = DataLoader(ds_test, **kw)

    model = ConvLSTMLocNet().to(device)
    print(f"[{name}] 参数量 {count_params(model)/1e6:.2f}M, 设备 {device}, "
          f"train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_losses, val_losses = [], []
    best_val, best_mae, best_epoch = float("inf"), float("inf"), -1
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tl = train_one_epoch(model, ld_train, opt, device, scaler, use_amp)
        vl, vmae = evaluate_val(model, ld_val, device, use_amp)
        train_losses.append(tl)
        val_losses.append(vl)
        if vmae < best_mae:   # 按任务指标(验证集中心距 MAE)选最优轮
            best_mae, best_val, best_epoch = vmae, vl, ep
            torch.save(model.state_dict(), run_dir / "best.pt")
        sched.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"epoch {ep:3d}/{epochs}  train_loss={tl:.5f}  val_loss={vl:.5f}  val_MAE={vmae:.1f}px "
              f"(best MAE {best_mae:.1f}px @ep{best_epoch})  [{time.time()-t0:.0f}s]", flush=True)
    print(f"训练完成, 最优轮 epoch {best_epoch}, val_MAE={best_mae:.1f}px")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(train_losses, lw=1.5, color="#257de0", label="训练损失")
    ax.plot(val_losses, lw=1.5, color="#f47230", label="验证损失")
    ax.axvline(best_epoch - 1, color="#9c9c9c", ls="--", lw=1, label=f"最优轮 ep{best_epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("focal loss")
    ax.set_title(f"{name} 训练曲线")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=150)
    plt.close(fig)

    # ---- test 集统一口径评估 ----
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    pred_centers = predict_centers(model, ld_test, device)
    # 逐序列读真值(与预测顺序一致, test 无增强)
    gt_centers = []
    for seq_path in ds_test.seqs:
        from data_utils import load_yolo_centers
        clbl = (seq_path.parent.parent / "labels" / "TD_center" / "yolo" / (seq_path.stem + ".txt"))
        cts = load_yolo_centers(clbl) if clbl.exists() else []
        gt_centers.append([(cx * SIZE, cy * SIZE) for cx, cy in cts])
    errs_px = []
    for pc, gc in zip(pred_centers, gt_centers):
        errs_px.extend(center_errors(pc, gc)["errs"])
    e = np.array(errs_px) if errs_px else np.array([])
    metrics = {"me": float(e.mean()) if len(e) else float("nan"),
               "mae": float(np.abs(e).mean()) if len(e) else float("nan"),
               "rmse": float(np.sqrt((e ** 2).mean())) if len(e) else float("nan"),
               "md": float(np.median(e)) if len(e) else float("nan"),
               "n": len(e)}
    metrics.update({f"{k}_deg": v * DEG_PER_PIX for k, v in metrics.items()
                    if k in ("me", "mae", "rmse", "md")})
    print(f"\n===== {name} 中心点定位(test 集, 统一口径) =====")
    print(f"MAE={metrics['mae']:.2f}px({metrics['mae_deg']:.2f}°)  RMSE={metrics['rmse']:.2f}px({metrics['rmse_deg']:.2f}°)  "
          f"MD={metrics['md']:.2f}px({metrics['md_deg']:.2f}°)  n={metrics['n']}")

    out = OUT_ROOT / "eval"
    metrics_path = out / f"{name}_loc_metrics.json"
    metrics_path.write_text(json.dumps({"model": name, "task": "localization",
                                        "n_test": len(ds_test), **metrics},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"指标已保存: {metrics_path}")

    _plot_examples(model, ds_test, device, out / f"{name}_loc_examples.png", name)


@torch.no_grad()
def _plot_examples(model, ds: SeqDataset, device, path: Path, name: str) -> None:
    """3 张 test 样本: T 帧 | 预测热图(argmax 标 +) | 真值中心叠加。"""
    model.eval()
    idxs = [0, len(ds) // 2, len(ds) - 1]
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for r, i in enumerate(idxs):
        frames, center = ds[i]
        pred = torch.sigmoid(model(frames[None].to(device))).squeeze().cpu().numpy()
        t_frame = frames[0, 0].numpy()
        axes[r, 0].imshow(t_frame, cmap="gray")
        axes[r, 0].set_title("输入 T 帧(共 7 帧序列)")
        axes[r, 1].imshow(pred, cmap="inferno")
        py, px = np.unravel_index(pred.argmax(), pred.shape)
        axes[r, 1].plot(px, py, "c+", ms=14, mew=2)
        axes[r, 1].set_title(f"预测热图({HEAT_SIZE}×{HEAT_SIZE}, + 为 argmax)")
        axes[r, 2].imshow(t_frame, cmap="gray")
        axes[r, 2].plot(center[0].item(), center[1].item(), "r.", ms=10)
        axes[r, 2].plot(px * SIZE / HEAT_SIZE, py * SIZE / HEAT_SIZE, "c+", ms=14, mew=2)
        axes[r, 2].set_title("叠加(红点=真值, 青+=预测)")
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle(f"{name} —— test 集热图定位示例", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"示例图已保存: {path}")


if __name__ == "__main__":
    main()
