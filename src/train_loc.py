"""成员C: 定位线模型训练 + 统一口径评估(TCLNet 式 heatmap 回归 / 物理增强版)。

统一口径(全组合同): 中心点定位指标一律由 eval_metrics.center_errors 计算,
输出 MAE / RMSE / MD, 像素与度数(0.11°/px)两种单位。

用法:
    python src/train_loc.py --model tclnet --epochs 100            # 基线③ TCLNet 式
    python src/train_loc.py --model physics --epochs 100           # 物理增强定位
    python src/train_loc.py --model tclnet --smoke                 # 2 epoch 冒烟测试

训练协议(与检测线对齐): 数据按台风划分(train 666/val 190/test 121),
batch=16, Adam lr=1e-3, seed=42, 每 epoch 在 val 上算损失, 取最优轮。

输出:
    runs/loc/<模型名>_e<epochs>/best.pt        最优权重
    runs/loc/<模型名>_e<epochs>/curves.png     训练/验证损失曲线
    out/eval/<模型名>_loc_metrics.json         test 集统一口径指标(供成员C汇总)
    out/eval/<模型名>_loc_examples.png         test 样本热图预测叠加示例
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

from data_utils import DATA_ROOT, DEG_PER_PIX, OUT_ROOT, PROJECT_ROOT, SIZE, load_ir_image
from eval_metrics import center_errors
from loc_data import LocDataset
from loc_models import HeatmapUNet, count_params, heatmap_focal_loss

SEED = 42


def train_one_epoch(model, loader, opt, device, scaler=None, use_amp=False):
    model.train()
    total, n = 0.0, 0
    for x, heat in loader:
        x, heat = x.to(device), heat.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(x)
            loss = heatmap_focal_loss(pred, heat)
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        total += loss.item() * x.shape[0]
        n += x.shape[0]
    return total / n


@torch.no_grad()
def evaluate_val(model, loader, device, use_amp=False, scale: float = 1.0) -> tuple[float, float]:
    """验证集: focal 损失 + argmax 中心距 MAE(px, 640 尺度)。

    热图 argmax 定位的最终指标是中心距, focal 损失与其不完全单调对齐,
    因此最优轮选择直接看 MAE(真值热图 argmax = 中心点, 无需读标签)。
    """
    model.eval()
    total, n = 0.0, 0
    errs = []
    for x, heat in loader:
        x, heat = x.to(device), heat.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(x)
            loss = heatmap_focal_loss(pred, heat)
        total += loss.item() * x.shape[0]
        n += x.shape[0]
        s = pred.shape[-1]   # 热图边长(训练分辨率, 640 或 320)
        for i in range(pred.shape[0]):
            py, px = torch.unravel_index(pred[i, 0].argmax(), (s, s))
            gy, gx = torch.unravel_index(heat[i, 0].argmax(), (s, s))
            errs.append(float(torch.hypot(px.float() - gx, py.float() - gy)) * scale)
    mae = float(np.mean(errs)) if errs else float("inf")
    return total / n, mae


@torch.no_grad()
def predict_centers(model, loader, device, tta: bool = False,
                    scale: float = 1.0) -> list[list[tuple[float, float]]]:
    """逐图预测: heatmap argmax → 中心点像素坐标。

    tta=True 时做 8 视角测试时增强(水平/垂直翻转 + 90°旋转的组合):
    各视角预测平均后再 argmax。真实峰在视角变换下保持位置一致, 而伪峰
    会互相抵消 —— 缓解"两个峰置信度接近时 argmax 选错"的问题。
    """
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        if not tta:
            pred = model(x).squeeze(1)
        else:
            acc = None
            for fh, fv in ((False, False), (True, False), (False, True), (True, True)):
                xs = x
                if fh:
                    xs = torch.flip(xs, dims=[3])
                if fv:
                    xs = torch.flip(xs, dims=[2])
                for k in range(2):
                    if k:
                        xs = torch.rot90(xs, k=1, dims=[2, 3])
                    p = torch.sigmoid(model(xs)).squeeze(1)
                    if k:
                        p = torch.rot90(p, k=-1, dims=[1, 2])
                    if fv:
                        p = torch.flip(p, dims=[1])
                    if fh:
                        p = torch.flip(p, dims=[2])
                    acc = p if acc is None else acc + p
            pred = acc / 8.0
        for h in pred:
            idx = int(torch.argmax(h.view(-1)))
            out.append([(float(idx % self_size(h)) * scale, float(idx // self_size(h)) * scale)])
    return out


def self_size(h) -> int:
    return h.shape[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="tclnet", choices=["tclnet", "physics"],
                    help="tclnet=单帧 T 帧 1 通道; physics=物理增强 3 通道")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2,
                    help="DataLoader 进程数; 内存紧张时降为 0")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-amp", action="store_true",
                    help="关闭混合精度(默认开启, 8GB 显存下 640×640 需要 AMP)")
    ap.add_argument("--tta", action="store_true",
                    help="评估时使用 8 视角测试时增强(缓解双峰置信度接近时的选峰错误)")
    ap.add_argument("--eval-only", action="store_true",
                    help="跳过训练, 直接加载 runs/loc/<模型名>_loc_e<epochs>/best.pt 评估")
    ap.add_argument("--size", type=int, default=SIZE,
                    help="训练分辨率(默认 640; 320 可改善 focal 正负平衡并提速 4x)")
    ap.add_argument("--device", default="", help="留空自动选 cuda/cpu")
    ap.add_argument("--smoke", action="store_true", help="冒烟测试: 少量数据 2 epoch")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    epochs = 2 if args.smoke else args.epochs
    name = f"{args.model}_loc_e{epochs}"
    run_dir = PROJECT_ROOT / "runs" / "loc" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    physics = args.model == "physics"
    common = dict(physics=physics, seed=SEED, size=args.size)
    ds_train = LocDataset("train", limit=24 if args.smoke else None, **common)
    ds_val = LocDataset("val", limit=24 if args.smoke else None, **common)
    ds_test = LocDataset("test", **common)
    scale = SIZE / args.size
    loader_kwargs = dict(batch_size=args.batch, shuffle=True, num_workers=args.workers,
                         pin_memory=device.type == "cuda")
    ld_train = DataLoader(ds_train, **loader_kwargs)
    ld_val = DataLoader(ds_val, batch_size=args.batch, num_workers=0, pin_memory=device.type == "cuda")
    ld_test = DataLoader(ds_test, batch_size=args.batch, num_workers=0, pin_memory=device.type == "cuda")

    model = HeatmapUNet(in_channels=3 if physics else 1).to(device)
    print(f"[{name}] 模型参数量 {count_params(model)/1e6:.2f}M, 设备 {device}, "
          f"train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")

    if args.eval_only:
        best_path = run_dir / "best.pt"
        if not best_path.exists():
            raise SystemExit(f"没有权重: {best_path}(先跑完整训练)")
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        _eval_test(model, ds_test, device, name, args.tta, physics, scale)
        return

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    train_losses, val_losses = [], []
    best_val, best_mae, best_epoch = float("inf"), float("inf"), -1
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tl = train_one_epoch(model, ld_train, opt, device, scaler, use_amp)
        vl, vmae = evaluate_val(model, ld_val, device, use_amp, scale)
        train_losses.append(tl)
        val_losses.append(vl)
        if vmae < best_mae:   # 按任务指标(验证集中心距 MAE)选最优轮
            best_mae, best_val, best_epoch = vmae, vl, ep
            torch.save(model.state_dict(), run_dir / "best.pt")
        sched.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()   # 释放缓存块, 缓解 WDDM 系统内存镜像增长
        print(f"epoch {ep:3d}/{epochs}  train_loss={tl:.5f}  val_loss={vl:.5f}  val_MAE={vmae:.1f}px "
              f"(best MAE {best_mae:.1f}px @ep{best_epoch})  [{time.time()-t0:.0f}s]", flush=True)
    print(f"训练完成, 最优轮 epoch {best_epoch}, val_MAE={best_mae:.1f}px, 权重 → {run_dir / 'best.pt'}")

    # ---- 训练曲线 ----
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
    _eval_test(model, ds_test, device, name, args.tta, physics, scale)


def _eval_test(model, ds_test: LocDataset, device, name: str, tta: bool, physics: bool,
               scale: float = 1.0) -> None:
    """test 集统一口径评估: 输出指标 json 与示例图。"""
    ld_test = DataLoader(ds_test, batch_size=8, num_workers=0, pin_memory=device.type == "cuda")
    pred_centers = predict_centers(model, ld_test, device, tta=tta, scale=scale)
    gt_centers = []
    for img in ds_test.imgs:
        clbl = (DATA_ROOT / "single_frame" / "ir" / "test"
                / "labels" / "TD_center" / "yolo" / (img.stem + ".txt"))
        gt_centers.append([(cx * SIZE, cy * SIZE)
                           for cx, cy in _read_centers(clbl)])
    errs_px = []
    for pc, gc in zip(pred_centers, gt_centers):
        errs_px.extend(center_errors(pc, gc)["errs"])
    metrics = _aggregate(errs_px)
    eval_name = f"{name}_tta" if tta else name
    print(f"\n===== {eval_name} 中心点定位(test 集, 统一口径) =====")
    print(f"ME={metrics['me']:.2f}px({metrics['me_deg']:.2f}°)  MAE={metrics['mae']:.2f}px({metrics['mae_deg']:.2f}°)")
    print(f"RMSE={metrics['rmse']:.2f}px({metrics['rmse_deg']:.2f}°)  MD={metrics['md']:.2f}px({metrics['md_deg']:.2f}°)  n={metrics['n']}")

    out = OUT_ROOT / "eval"
    metrics_path = out / f"{eval_name}_loc_metrics.json"
    metrics_path.write_text(json.dumps({"model": eval_name, "task": "localization",
                                        "n_test": len(ds_test.imgs), **metrics},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"指标已保存: {metrics_path}")

    _plot_examples(model, ds_test, device, out / f"{eval_name}_loc_examples.png", eval_name, scale)


def _read_centers(path: Path) -> list[tuple[float, float]]:
    from data_utils import load_yolo_centers
    return load_yolo_centers(path) if path.exists() else []


def _aggregate(errs_px: list[float]) -> dict:
    if not errs_px:
        return {"me": float("nan"), "mae": float("nan"), "rmse": float("nan"),
                "md": float("nan"), "n": 0}
    e = np.array(errs_px)
    out = {"me": float(e.mean()), "mae": float(np.abs(e).mean()),
           "rmse": float(np.sqrt((e ** 2).mean())), "md": float(np.median(e)), "n": len(e)}
    out.update({f"{k}_deg": v * DEG_PER_PIX for k, v in out.items()
                if k in ("me", "mae", "rmse", "md")})
    out["errs_px"] = [float(x) for x in e]
    return out


@torch.no_grad()
def _plot_examples(model, ds: LocDataset, device, path: Path, name: str,
                   scale: float = 1.0) -> None:
    """画 3 张 test 样本: 原图 | 预测热图(argmax 标 +) | 真值中心(o)。"""
    model.eval()
    idxs = [0, len(ds) // 2, len(ds) - 1]
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for r, i in enumerate(idxs):
        x, heat_gt = ds[i]
        pred = torch.sigmoid(model(x[None].to(device))).squeeze().cpu().numpy()
        hgt = heat_gt.squeeze().numpy()
        t_frame = x[0].numpy() if x.shape[0] == 1 else x[0].numpy()
        axes[r, 0].imshow(t_frame, cmap="gray")
        axes[r, 0].set_title(f"输入 {'T帧' if x.shape[0]==1 else '通道0(T帧)'}")
        axes[r, 1].imshow(pred, cmap="inferno")
        py, px = np.unravel_index(pred.argmax(), pred.shape)
        axes[r, 1].plot(px, py, "c+", ms=14, mew=2)
        axes[r, 1].set_title(f"预测热图(+ 为 argmax)")
        axes[r, 2].imshow(t_frame, cmap="gray")
        gt = np.argwhere(hgt > 0.5)
        if len(gt):
            axes[r, 2].plot(gt[:, 1].mean() * scale, gt[:, 0].mean() * scale, "r.", ms=10)
        axes[r, 2].plot(px * scale, py * scale, "c+", ms=14, mew=2)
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
