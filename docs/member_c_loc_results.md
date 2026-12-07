# 成员C —— 定位线实验结果汇总

> 实验机:RTX 5060 Laptop GPU(8GB) | 日期:2026-12-07 | 本文件为报告 I.C/I.E 章节素材

## 实验设置(与检测线同口径)

| 项 | 设置 |
|---|---|
| 数据 | 与成员A 相同的按台风划分: train 666 / val 190 / test 121 |
| 模型 | UNet 式编码器-解码器 heatmap 回归(4.7M 参数) |
| 目标 | 高斯热图(sigma=4px), 预测取 argmax 为定位结果 |
| 训练 | 320×320 输入, batch=16, Adam lr=1e-3, AMP, cosine LR, seed=42, 150 epochs, 按 val 中心距 MAE 选最优轮 |
| 损失 | CenterNet 式惩罚衰减 focal 损失 + 正像素加权 ×50(见"关键发现"第 1 条) |
| 评估 | **统一口径**(src/eval_metrics.py center_errors): ME/MAE/RMSE/MD(像素与度数) |

## 结果对比(test 集, 121 图)

| 模型 | 输入 | MAE(°) | RMSE(°) | MD(°) | MAE(px) | MD(px) |
|---|---|---|---|---|---|---|
| TCLNet 式基线(基线③) | T 帧(1ch) | 9.29 | 14.32 | **2.40** | 84.5 | 21.8 |
| 简化物理增强定位 | [T, 时域差分, 空间梯度](3ch) | 11.98 | 16.67 | 5.76 | 108.9 | 52.4 |
| (对照: 单帧 YOLO 框中心, 成员A) | — | 4.74~7.62 | — | 0.85~1.42 | 43~69 | 7.7~12.9 |

## 关键发现

1. **MSE 热图回归坍缩(focal 损失的必要性)**: 高斯峰(sigma=4)仅占全图 ~0.1% 像素,
   直接 MSE 训练收敛到"预测全零图"(val MSE 1e-5 看似完美, 实际 argmax 是噪声,
   MAE 高达 29°)。这是热图回归的标准陷阱(CenterNet 3.3 节同述), 改用惩罚衰减
   focal 损失解决; 又因全分辨率热图的正负像素比 890:1(CenterNet 128×128 输出仅
   35:1), 加正像素加权 ×50 补偿梯度稀释。
2. **320 分辨率协议**: 640×640 下负像素太多, 100 epoch 仍欠拟合训练集(训练 MAE 94px);
   320×320 输入把负像素减 4 倍, 训练集拟合与 val MAE 同步改善(最终 tclnet
   val MAE ~73px)。argmax 量化误差 2px(0.22°)可忽略。
3. **热图定位的误差分布是双峰的**: 中位数只有 2.4°(优于检测框中心的 MD), 但约 1/3
   的图完全选错峰(误差 >100px)拉高 MAE。检查发现这些图上模型常有两个置信度接近
   的候选峰(正确峰往往是第 2 名)。TTA(8 视角平均)对此收益有限。
4. **物理增强(差分/梯度通道)在 320 协议下未带来增益**(MAE 11.98° vs 9.29°):
   与 640 协议下 MD 改善(70.5 vs 103.8px)相反。可能原因: 320 输入下差分/梯度
   通道经双线性降采样后被平滑, 物理先验的细节信息损失。可作为讨论素材。
5. **定位线 vs 检测框中心**: heatmap 定位的 MD(2.40°)显著优于 YOLO 框中心
   (0.85~1.42°除外——yolo11n 的 MD 0.97°更小, 但注意 yolo11n 只配对 27~120 个
   高置信度预测, 且框中心天然依赖检测成功)。定位线的优势在于不依赖检测框、
   直接输出中心点; 劣势是少数图选错峰导致 MAE 偏大。

## 图表位置

- 训练曲线: `runs/loc/tclnet_loc_e150/curves.png` 等
- 热图定位示例: `out/eval/tclnet_loc_e150_loc_examples.png`
- 定位线对比图/表: `out/eval/loc_comparison.png` / `loc_comparison.md`(summarize_loc.py)

## 复现命令

```bash
python src/prepare_yolo_dataset.py
python src/prepare_loc_cache.py --model tclnet --all --size 320
python src/prepare_loc_cache.py --model physics --all --size 320
python src/train_loc.py --model tclnet --epochs 150 --batch 16 --size 320
python src/train_loc.py --model physics --epochs 150 --batch 16 --size 320
python src/summarize_loc.py
```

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
