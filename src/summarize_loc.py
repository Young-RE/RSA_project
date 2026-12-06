"""成员C: 定位线模型对比汇总 —— 读 out/eval/*_loc_metrics.json, 出误差对比图与表格。

(与 compare_models.py 配套: 检测线汇总用 compare_models.py, 定位线用本脚本;
 颜色固定按模型名分配, 同一模型在所有图中颜色一致。)

用法:
    python src/summarize_loc.py

输出:
    out/eval/loc_comparison.png    MAE/MD 对比横向条形图(度数)
    out/eval/loc_comparison.md    报告可直接粘贴的定位指标表
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import plot_setup  # noqa: F401  中文字体设置
import matplotlib.pyplot as plt

from data_utils import OUT_ROOT

# 验证过的色板(dataviz 规范), 固定槽位按模型名排序分配
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
METRIC_NAMES = {"mae": "MAE", "rmse": "RMSE", "md": "MD"}


def main() -> None:
    files = sorted((OUT_ROOT / "eval").glob("*_loc_metrics.json"))
    if not files:
        raise SystemExit("out/eval/ 下没有定位指标 json, 先跑 train_loc.py / train_convlstm_loc.py")

    names, mae, rmse, md, n_test = [], [], [], [], []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        names.append(d["model"])
        mae.append(d["mae_deg"])
        rmse.append(d["rmse_deg"])
        md.append(d["md_deg"])
        n_test.append(d.get("n_test", "-"))

    order = np.argsort(mae)[::-1]   # MAE 从小到大 → 自下而上
    names = [names[i] for i in order]
    mae = [mae[i] for i in order]
    rmse = [rmse[i] for i in order]
    md = [md[i] for i in order]
    n_test = [n_test[i] for i in order]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(names))]

    # ---- 表格 ----
    lines = ["| 模型 | MAE(°) | RMSE(°) | MD(°) | 配对 n |",
             "|---|---|---|---|---|"]
    for nm, a, r, m, n in zip(names, mae, rmse, md, n_test):
        lines.append(f"| {nm} | {a:.2f} | {r:.2f} | {m:.2f} | {n} |")
    out = OUT_ROOT / "eval"
    md_path = out / "loc_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已保存: {md_path}")

    # ---- 图: MAE 与 MD 两个小图(避免双轴), 横向条形 + 直接标注 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, max(2.6, 0.55 * len(names) + 1)))
    for ax, metric, vals in ((axes[0], "MAE", mae), (axes[1], "MD", md)):
        y = np.arange(len(names))
        ax.barh(y, vals, height=0.6, color=colors)
        for yi, v in zip(y, vals):
            ax.text(v + 0.08, yi, f"{v:.2f}", va="center", fontsize=9, color="#191919")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel(f"中心点 {metric} (°)")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("定位线模型中心点误差对比(test 集, 统一口径 eval_metrics.py)", fontsize=11)
    fig.tight_layout()
    fig_path = out / "loc_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"已保存: {fig_path}")

    print(f"\n{'模型':<30} {'MAE°':>7} {'RMSE°':>7} {'MD°':>7} {'n':>5}")
    for nm, a, r, m, n in zip(names, mae, rmse, md, n_test):
        print(f"{nm:<30} {a:>7.2f} {r:>7.2f} {m:>7.2f} {n:>5}")


if __name__ == "__main__":
    main()
