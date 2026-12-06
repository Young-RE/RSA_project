"""自定义模块注册 —— 让 ultralytics 能解析含 CBAM 的模型 yaml。

原理: ultralytics.nn.tasks.parse_model 在模块全局命名空间里按名字查找层类型,
本文件把 CBAM 注入该命名空间后, yaml 里写 `- [-1, 1, CBAM, [channels]]` 即可。

用法: 训练脚本 import 本文件(见 train_member_a_yolo.py, 已自动导入)。
"""
import torch
from torch import nn


class ChannelAttention(nn.Module):
    """通道注意力: 平均池化 + 最大池化共享一个 MLP, 输出逐通道权重。"""

    def __init__(self, channels: int, ratio: int = 16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // ratio, channels, 1, bias=False),
        )

    def forward(self, x):
        w = torch.sigmoid(self.fc(self.avg(x)) + self.fc(self.max(x)))
        return x * w


class SpatialAttention(nn.Module):
    """空间注意力: 沿通道取均值/最大值拼成 2 通道图, 卷积出逐位置权重。"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w


class CBAM(nn.Module):
    """Convolutional Block Attention Module: 通道注意力 + 空间注意力, 不改变特征形状。"""

    def __init__(self, channels: int, ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


class TemporalAttn(nn.Module):
    """时序注意力输入模块(成员D 自身模型): 对 3 通道时序输入 [T, T-Δ, T-2Δ]
    做逐像素时序注意力融合, 输出同样 3 通道(形状不变), 后接标准 stem。

    三个时刻各经一个 3×3 卷积提特征, 再用 1×1 卷积 + softmax 学出逐像素的
    时序权重(云系移动快慢/生消在空间上并不均匀, 权重逐像素自适应), 加权
    融合后逐通道投影回单通道, 得到"注意力增强的时序合成图"。

    设计为形状不变(3→3, 分辨率不变)的原因: ultralytics 对自定义层假定
    形状不变, 且这样标准 stem 的预训练权重可以完全加载。
    """

    def __init__(self, channels: int = 3, mid: int = 8):
        super().__init__()
        self.temporal_frames = channels
        self.feat = nn.ModuleList([
            nn.Conv2d(1, mid, 3, stride=1, padding=1, bias=False)
            for _ in range(channels)])
        self.bn = nn.ModuleList([nn.BatchNorm2d(mid) for _ in range(channels)])
        self.attn = nn.Sequential(
            nn.Conv2d(mid * channels, channels, 1, bias=False),
            nn.Softmax(dim=1),
        )
        self.proj = nn.ModuleList([nn.Conv2d(mid, 1, 1, bias=False) for _ in range(channels)])
        self.bn_out = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # x: (B, 3, H, W), 三个通道分别为三个时刻
        feats = [bn(conv(x[:, i:i + 1]))
                 for i, (conv, bn) in enumerate(zip(self.feat, self.bn))]
        w = self.attn(torch.cat(feats, dim=1))            # (B, 3, H, W) 逐像素时序权重
        fused = torch.cat([proj(feats[i]) * w[:, i:i + 1]
                           for i, proj in enumerate(self.proj)], dim=1)  # 加权融合
        return self.act(self.bn_out(fused))               # (B, 3, H, W) 形状不变


def register() -> None:
    """把自定义层注入 ultralytics 的解析命名空间。"""
    import ultralytics.nn.tasks as tasks
    tasks.CBAM = CBAM
    tasks.ChannelAttention = ChannelAttention
    tasks.SpatialAttention = SpatialAttention
    tasks.TemporalAttn = TemporalAttn


def load_pretrained_with_inserted_layer(model, weights_path: str, insert_index: int = 0):
    """加载预训练权重到"在 backbone 头部插入了自定义层"的模型。

    插入层使后续所有层索引整体 +1, 直接 load 只能匹配到插入点之前的层。
    本函数把预训练 state_dict 的层索引重映射(插入点之后 +1)后 strict=False 加载:
    - 插入的自定义层随机初始化;
    - Detect 头通道不匹配(COCO nc=80 vs 本项目 nc=1)照常跳过。

    用法(train_member_a_yolo.py 已接入):
        model = YOLO(yaml_path)
        load_pretrained_with_inserted_layer(model, "weights/yolo11n.pt")
    """
    import torch
    from ultralytics.nn.tasks import load_checkpoint

    base, _ckpt = load_checkpoint(weights_path, device="cpu")
    sd = base.state_dict()
    remapped = {}
    n_insert = 0
    for key, val in sd.items():
        # 键形如 model.<i>.<rest>, 插入点之后的层索引 +1
        prefix, _, rest = key.partition(".")
        if prefix == "model":
            idx, _, tail = rest.partition(".")
            if idx.isdigit():
                i = int(idx)
                if i >= insert_index:
                    n_insert += 1
                    key = f"model.{i + 1}.{tail}"
        remapped[key] = val
    # 只保留形状一致的参数, 其余(自定义层/Detect 头 nc 不匹配)随机初始化
    target_sd = model.model.state_dict()
    filtered = {k: v for k, v in remapped.items()
                if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape)}
    skipped = len(remapped) - len(filtered)
    model.model.load_state_dict(filtered, strict=False)
    print(f"[custom_modules] 预训练权重 {weights_path}: "
          f"{len(filtered)}/{len(sd)} 项加载(索引重映射 {n_insert} 项, "
          f"形状不匹配跳过 {skipped} 项: 自定义层/Detect 头随机初始化)")
    return len(filtered)


register()
