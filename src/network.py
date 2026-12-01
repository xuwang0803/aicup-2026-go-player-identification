"""官方 baseline 模型架構的節錄（取自 AILAB-NDHU/AICup-2026-Tutorial 的 network.py）：保留 ResidualBlock 與 GoPlayerResNet，刪去沒有用到的 GoRankResNet。ResidualBlock 的程式沒有更動；GoPlayerResNet 只改寫說明文字與排版，計算相同。"""
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class GoPlayerResNet(nn.Module):
    """輸入 (B, 17, 19, 19)，輸出 (B, 256) L2 正規化 embedding。"""

    def __init__(self, in_channels=17, num_channels=128, num_blocks=16, embed_dim=256):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp_head = nn.Sequential(
            nn.Linear(num_channels, num_channels // 2),
            nn.ReLU(),
            nn.Linear(num_channels // 2, embed_dim)
        )

    def forward(self, x):
        out = F.relu(self.bn_in(self.conv_in(x)))
        out = self.layers(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.mlp_head(out)
        return F.normalize(out, p=2, dim=1)
