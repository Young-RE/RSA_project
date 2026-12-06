# 成员C —— 定位线实验结果汇总(占位, 训练完成后填充)

> 实验机:RTX 5060 Laptop GPU(8GB) | 日期:2026-12-07 | 本文件为报告 I.C/I.E 章节素材

## 实验设置(与检测线同口径)

| 项 | 设置 |
|---|---|
| 数据 | 与成员A 相同的按台风划分: train 666 / val 190 / test 121 |
| 模型 | UNet 式编码器-解码器 heatmap 回归(4.7M 参数) |
| 目标 | 高斯热图(sigma=4px), 预测取 argmax 为定位结果 |
| 训练 | batch=12, Adam lr=1e-3, AMP, cosine LR, seed=42, 100 epochs, 按 val 中心距 MAE 选最优轮 |
| 损失 | CenterNet 式惩罚衰减 focal 损失 + 正像素加权 ×50(见"关键发现"第 1 条) |
| 评估 | **统一口径**(src/eval_metrics.py center_errors): ME/MAE/RMSE/MD(像素与度数) |

## 结果对比(test 集, 121 图)

| 模型 | 输入 | MAE(°) | RMSE(°) | MD(°) | MAE(px) |
|---|---|---|---|---|---|
| TCLNet 式基线(基线③) | T 帧(1ch) | — | — | — | — |
| 简化物理增强定位 | [T, 时域差分, 空间梯度](3ch) | — | — | — | — |
| (对照: 单帧 YOLO 框中心, 成员A 结果) | — | 4.74~7.62 | — | 0.85~1.42 | — |

## 关键发现(占位)

1. **MSE 热图回归坍缩(focal 损失的必要性)**: 高斯峰(sigma=4)仅占全图 ~0.1% 像素,
   直接 MSE 训练收敛到"预测全零图"(val MSE 1e-5 看似完美, 实际 argmax 是噪声,
   MAE 高达 29°)。这是热图回归的标准陷阱(CenterNet 3.3 节同述), 改用惩罚衰减
   focal 损失解决; 又因 640×640 全分辨率热图的正负像素比 890:1(CenterNet
   128×128 输出仅 35:1), 加正像素加权 ×50 补偿梯度稀释。
2. (待填: 物理增强 vs TCLNet 基线的净增益/亏损及归因)
3. (待填: heatmap 定位 vs 检测框中心的定位精度对比 —— 定位线是否更准)

## 图表位置

- 训练曲线: `runs/loc/<name>/curves.png`
- 热图定位示例: `out/eval/<name>_loc_examples.png`
- 定位线对比图/表: `out/eval/loc_comparison.png` / `loc_comparison.md`(summarize_loc.py)

## 复现命令

```bash
python src/prepare_yolo_dataset.py
python src/prepare_loc_cache.py --model tclnet --all
python src/prepare_loc_cache.py --model physics --all
python src/train_loc.py --model tclnet --epochs 100
python src/train_loc.py --model physics --epochs 100
python src/summarize_loc.py
```
