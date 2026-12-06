# 成员D —— 多帧时序线实验结果汇总(占位, 训练完成后填充)

> 实验机:RTX 5060 Laptop GPU(8GB) | 日期:2026-12-07 | 本文件为报告 D 章/II 章素材

## 实验设置

| 项 | 设置 |
|---|---|
| 数据 | 多帧序列 (7,640,640), [T, T-Δ, ..., T-6Δ], 6h 间隔 |
| 划分 | 与成员A 相同的按台风划分: train 666 / val 190 / test 121 |
| | ⚠️ dataset 自带 train/val 划分有 15 个台风重叠(泄漏), 一律用本管线重划 |
| 定位损失 | 与成员C 相同的 focal 损失(惩罚衰减 + 正像素加权, 见 member_c_loc_results.md) |
| 评估 | 检测: evaluate_model.py(AP/FROC); 定位: eval_metrics.center_errors(MAE/MD) |

## 结果对比(test 集, 121 图 / 121 目标)

### 时序定位基线(与单帧定位基线可比)

| 模型 | 输入 | MAE(°) | RMSE(°) | MD(°) |
|---|---|---|---|---|
| ConvLSTM 时序定位 | 7 帧序列 | — | — | — |
| (对照: TCLNet 单帧, 成员C) | T 帧 | — | — | — |

### 时序增强 YOLO(自身模型, 复用成员A 框架)

| 模型 | 输入/模块 | AP@IoU0.5 | AR | 中心点 MD(°) |
|---|---|---|---|---|
| temporal_yolo11_frames | [T, T-Δ, T-2Δ] | — | — | — |
| temporal_yolo11_tcopy(对照) | [T, T, T] | — | — | — |
| temporal_yolo11_attn | [T, T-Δ, T-2Δ] + TemporalAttn | — | — | — |
| (对照: 单帧 yolo11n, 成员A) | T 灰度 | 0.4572 | 0.9504 | 0.97 |

## 关键发现(占位)

1. (待填: 时序输入 vs [T,T,T] 同协议对照的净增益 —— 时序信息的干净归因)
2. (待填: TemporalAttn 模块的增益)
3. (待填: 与单帧最强基线 yolo11n 0.4572 的比较 —— 验收标准"超过单帧 YOLOv8 基线")
4. (待填: ConvLSTM 时序定位 vs 单帧 TCLNet 定位 —— 时序信息对定位任务的增益)

## 图表位置

- 训练曲线: `runs/train/<name>/curves.png`, `runs/loc/<name>/curves.png`
- FROC: `out/eval/<name>_test_froc.png`, 合并对比 `out/eval/comparison_froc.png`
- 定位对比: `out/eval/loc_comparison.png`

## 复现命令

```bash
python src/train_convlstm_loc.py --epochs 100
python src/prepare_temporal_yolo.py --mode frames && python src/prepare_temporal_yolo.py --mode tcopy
python src/train_member_a_yolo.py --model weights/yolo11n.pt --data out/yolo_ir_temporal_frames/data.yaml --epochs 100 --name temporal_yolo11_frames_e100
python src/train_member_a_yolo.py --model weights/yolo11n.pt --data out/yolo_ir_temporal_tcopy/data.yaml --epochs 100 --name temporal_yolo11_tcopy_e100
python src/train_member_a_yolo.py --model src/models/temporal_yolo11.yaml --weights weights/yolo11n.pt --data out/yolo_ir_temporal_frames/data.yaml --epochs 100 --name temporal_yolo11_attn_e100
python src/evaluate_model.py --weights runs/train/<name>/weights/best.pt --images out/yolo_ir_temporal_frames/test/images
python src/compare_models.py
```
