"""成员C: 定位线模型定义 —— UNet 式编码器-解码器 heatmap 回归。

- TCLNet 式基线(heatmap 回归): 输入单帧红外 1 通道, 输出高斯热图, argmax 定位。
- 简化物理增强版: 输入 3 通道 [T 帧, 时域差分, 空间梯度], 结构不变, 只换输入通道数。

设计要点(写进报告 D 章):
- 编码器-解码器 + 跳跃连接(UNet 风格), 与 TCLNet 的 heatmap 回归思想一致;
- 输出热图分辨率 640×640, 与输入同尺寸, argmax 无量化误差;
- 轻量通道数(32/64/128/256), 666 张训练图下控制过拟合, 单卡 8GB 可训。
"""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    """双卷积块: conv-bn-relu ×2, 不改变空间尺寸。"""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """下采样: stride-2 卷积 + 双卷积块。"""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False)
        self.block = ConvBlock(cout, cout)

    def forward(self, x):
        return self.block(self.conv(x))


class Up(nn.Module):
    """上采样: 双线性插值 ×2 + 跳跃连接拼接 + 双卷积块。"""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = ConvBlock(cin, cout)

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class HeatmapUNet(nn.Module):
    """UNet 式 heatmap 回归网络。

    参数:
        in_channels: 1 = 单帧 TCLNet 式基线; 3 = 物理增强([T, 时域差分, 空间梯度])
        base:        第一层通道数
    """

    def __init__(self, in_channels: int = 1, base: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.inc = ConvBlock(in_channels, base)          # 640
        self.d1 = Down(base, base * 2)                   # 320
        self.d2 = Down(base * 2, base * 4)               # 160
        self.d3 = Down(base * 4, base * 8)               # 80
        self.d4 = Down(base * 8, base * 8)               # 40  bottleneck
        self.u3 = Up(base * 8 + base * 8, base * 4)      # 80
        self.u2 = Up(base * 4 + base * 4, base * 2)      # 160
        self.u1 = Up(base * 2 + base * 2, base)          # 320
        self.u0 = Up(base + base, base)                  # 640
        self.head = nn.Conv2d(base, 1, 1)                # 640×640 热图

    def forward(self, x):
        e0 = self.inc(x)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        e4 = self.d4(e3)
        d3 = self.u3(e4, e3)
        d2 = self.u2(d3, e2)
        d1 = self.u1(d2, e1)
        d0 = self.u0(d1, e0)
        return self.head(d0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def heatmap_focal_loss(pred: torch.Tensor, gt: torch.Tensor,
                       gamma: float = 2.0, beta: float = 4.0,
                       pos_weight: float = 50.0) -> torch.Tensor:
    """CenterNet 式惩罚衰减 focal 损失(热图回归标准做法)+ 正像素加权。

    pred: 模型输出 logits; gt: [0,1] 高斯热图。
    直接 MSE 会把稀疏热图坍缩到全零图(零图即近似最优解, 见 CenterNet 3.3 节),
    focal 损失解决坍缩问题:
    - 正像素: -(1-p)^γ · gt · log(p), 按 gt 软权重, 难样本(低 p)损失不衰减;
    - 负像素: -(1-gt)^β · p^γ · log(1-p), 离真值越远权重越小(惩罚衰减);
    - 归一化: 正像素总权重, 与图像内目标数无关。
    本项目热图 640×640 全分辨率, 正负像素比 ~890:1(CenterNet 输出 128×128
    时仅 ~35:1), 故加 pos_weight=50 补偿正样本梯度被稀释的问题。
    """
    p = torch.sigmoid(pred)
    pos = gt > 0.0
    n_pos = pos.float().sum().clamp(min=1.0)
    log_p = torch.log(p.clamp(min=1e-6))
    log_1mp = torch.log((1.0 - p).clamp(min=1e-6))
    pos_loss = -(gt * ((1.0 - p) ** gamma) * log_p)[pos].sum() / n_pos
    neg_loss = -(((1.0 - gt) ** beta) * (p ** gamma) * log_1mp)[~pos].sum() / n_pos
    return pos_weight * pos_loss + neg_loss


if __name__ == "__main__":
    # 快速结构自测: 两种输入通道数前向跑通
    for cin in (1, 3):
        m = HeatmapUNet(in_channels=cin)
        x = torch.randn(2, cin, 640, 640)
        y = m(x)
        print(f"in_channels={cin}: 参数量 {count_params(m)/1e6:.2f}M, "
              f"输入 {tuple(x.shape)} → 输出 {tuple(y.shape)}")
        assert y.shape == (2, 1, 640, 640)
    print("结构自测通过 [OK]")
