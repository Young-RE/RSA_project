# 成员D —— 多帧时序线实验结果汇总

> 实验机:RTX 5060 Laptop GPU(8GB) | 日期:2026-12-07 | 本文件为报告 D 章/II 章素材

## 实验设置

| 项 | 设置 |
|---|---|
| 数据 | 多帧序列 (7,640,640), [T, T-Δ, ..., T-6Δ], 6h 间隔 |
| 划分 | 与成员A 相同的按台风划分: train 666 / val 190 / test 121 |
| | ⚠️ dataset 自带 train/val 划分有 15 个台风重叠(泄漏), 一律用本管线重划 |
| 评估 | 检测: evaluate_model.py(AP/FROC, IoU=0.5); 定位: eval_metrics.center_errors(MAE/MD) |

## 结果对比(test 集, 121 图 / 121 目标)

### 时序增强 YOLO(自身模型, 复用成员A 框架, 全组创新点)

| 模型 | 输入/模块 | AP@IoU0.5 | AR | 中心点 MAE(°) | 中心点 MD(°) |
|---|---|---|---|---|---|
| **temporal_yolo11_frames** | [T, T-Δ, T-2Δ] 3 通道 | **0.5683** | 0.9091 | **4.18** | **0.73** |
| temporal_yolo11_tcopy(对照) | [T, T, T] 3 通道 | 0.4572 | 0.9504 | 4.74 | 0.97 |
| temporal_yolo11_attn | [T, T-Δ, T-2Δ] + TemporalAttn 模块 | 0.2424 | 0.9587 | 8.06 | 1.10 |
| (对照: 单帧 yolo11n, 成员A) | T 灰度复制 3 通道 | 0.4572 | 0.9504 | 4.74 | 0.97 |
| (对照: DINO, 成员B) | 单帧 | 0.4530 | 0.9835 | 7.75 | 1.54 |

### 时序定位基线(ConvLSTM, 与成员C 单帧定位基线可比)

| 模型 | 输入 | MAE(°) | RMSE(°) | MD(°) |
|---|---|---|---|---|
| ConvLSTM 时序定位 | 7 帧序列 | 13.68 | 18.47 | 11.59 |
| (对照: TCLNet 单帧, 成员C) | T 帧 | **9.29** | 14.32 | **2.40** |
| (对照: 物理增强, 成员C) | 3ch 先验 | 11.98 | 16.67 | 5.76 |

## 关键发现(报告 D 章/II 章素材)

1. **时序输入的干净消融(+0.111 AP, +24% 相对提升)**: 对照实验 temporal_yolo11_tcopy
   与成员A 的单帧 yolo11n 在 AP/AR/中心点误差上**逐位一致**(0.4572/0.9504/4.74/0.97),
   证明两轮训练协议完全等价; 仅把输入从 [T,T,T] 换成 [T, T-Δ, T-2Δ] 即获得
   AP 0.4572 → 0.5683, 且中心点 MD 从 0.97° 改善到 0.73°。多帧时序上下文
   带来的增益在报告中可完全归因于输入表示, 不含网络结构/训练协议混淆。
   时序版同时超过 DINO(0.4530), 成为全组最优检测模型。
2. **AR 小幅下降(0.9504 → 0.9091)的解释**: 时序输入下模型更"挑剔", 少报了部分
   低置信度真值, 但精度大幅提升; 两者在 FROC 上可对比(时序版在低 FPI 区灵敏度更高)。
3. **TemporalAttn 模块未带来增益(AP 0.2424)**: 输入级时序注意力模块的 stem 层
   随机初始化, 100 epoch 内未能恢复到预训练性能。结论: 创新点的主体是
   **时序输入表示本身**, 而非额外注意力模块——这是本次实验最有价值的负结果,
   报告可讨论"预训练权重的迁移价值 > 手工设计的时序模块"。
4. **ConvLSTM 时序基线弱于单帧 TCLNet 定位(13.68° vs 9.29°)**: 0.36M 参数的
   ConvLSTM 网络(7 帧传播, 80×80 隐状态)容量远小于 4.7M 的 UNet, val 曲线
   ep55 后过拟合。说明"时序信息有用"需要足够的特征提取能力承载;
   时序增益的真正兑现发生在检测骨干(YOLO)而非小型 LSTM 回归网络。
5. **验收标准达成**: 时序增强 YOLO AP 0.5683 显著超过单帧 YOLOv8 基线 0.3298
   (与 yolo11n 0.4572 的对比见发现 1), 全组创新点成立。

## 图表位置

- 训练曲线: `runs/train/temporal_yolo11_*_e100/curves.png`, `runs/loc/convlstm_loc_e100/curves.png`
- FROC: `out/eval/temporal_yolo11_*_e100_test_froc.png`, 合并对比 `out/eval/comparison_froc.png`
- 对比总表: `out/eval/comparison_table.md`
- 定位对比: `out/eval/loc_comparison.png`

## 复现命令

```bash
python src/train_convlstm_loc.py --epochs 100
python src/prepare_temporal_yolo.py --mode frames && python src/prepare_temporal_yolo.py --mode tcopy
python src/train_member_a_yolo.py --model weights/yolo11n.pt --data out/yolo_ir_temporal_frames/data.yaml --epochs 100 --name temporal_yolo11_frames_e100
python src/train_member_a_yolo.py --model weights/yolo11n.pt --data out/yolo_ir_temporal_tcopy/data.yaml --epochs 100 --name temporal_yolo11_tcopy_e100
python src/train_member_a_yolo.py --model src/models/temporal_yolo11.yaml --weights weights/yolo11n.pt --data out/yolo_ir_temporal_frames/data.yaml --epochs 100 --name temporal_yolo11_attn_e100
python src/evaluate_model.py --weights runs/train/<name>/weights/best.pt --images out/yolo_ir_temporal_frames/test/images
python src/compare_models.py && python src/summarize_loc.py
```
