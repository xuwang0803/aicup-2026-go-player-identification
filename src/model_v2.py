"""改良版棋風模型 v2。
和官方 baseline 的差別：
1. 輸入多了「這一手實際下在哪」與一層全 1（讓卷積知道棋盤邊界）。
2. 不把位置資訊平均掉：取「落子點上的特徵」+「全盤平均特徵」+「落點座標 embedding」+「手數 embedding」。
3. 訓練用 AAM-softmax（ArcFace 類）直接分辨 7,600 位訓練玩家，對象是「同一人隨機 M 手」的平均向量。
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from network import ResidualBlock

IN_PLANES = 19


def v2_windows(states, moves, g, is_black):
    """g: 全域位置 (B,)。回傳 x (B,19,19,19) uint8、落點 (B,) int64、手數 k 需另外提供。"""
    B = len(g)
    idx = g[:, None] + np.arange(-7, 1)[None, :]
    bits = np.unpackbits(states[idx], axis=-1, count=361).reshape(B, 8, 2, 19, 19)
    b = is_black[:, None, None, None]
    own = np.where(b, bits[:, :, 0], bits[:, :, 1])
    opp = np.where(b, bits[:, :, 1], bits[:, :, 0])
    pt = (moves[g].astype(np.int64) % 361)
    extra = np.zeros((B, 3, 361), np.uint8)
    extra[:, 0] = is_black[:, None]
    extra[np.arange(B), 1, pt] = 1
    extra[:, 2] = 1
    x = np.concatenate([own, opp, extra.reshape(B, 3, 19, 19)], axis=1)
    return x, pt


class StyleNetV2(nn.Module):
    def __init__(self, channels=128, blocks=10, embed_dim=256, n_kbuckets=41):
        super().__init__()
        self.conv_in = nn.Conv2d(IN_PLANES, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.coord = nn.Embedding(361, 32)
        self.kemb = nn.Embedding(n_kbuckets, 16)
        self.n_kbuckets = n_kbuckets
        self.head = nn.Sequential(nn.Linear(2 * channels + 48, 512), nn.ReLU(), nn.Linear(512, embed_dim))

    def forward(self, x, pt, k):
        f = self.layers(F.relu(self.bn_in(self.conv_in(x))))
        B, C = f.shape[:2]
        flat = f.view(B, C, 361)
        f_move = flat.gather(2, pt.view(B, 1, 1).expand(B, C, 1)).squeeze(2)
        f_glob = flat.mean(2)
        kb = torch.clamp(k // 10, max=self.n_kbuckets - 1)
        h = torch.cat([f_move, f_glob, self.coord(pt), self.kemb(kb)], 1)
        return self.head(h)  # 未正規化；聚合後再 L2 正規化


class AAMSoftmax(nn.Module):
    def __init__(self, embed_dim, n_classes, s=30.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, embed_dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, y):
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        c = cos.gather(1, y[:, None])
        sin = torch.sqrt((1 - c * c).clamp_min(1e-7))
        phi = c * math.cos(self.m) - sin * math.sin(self.m)
        phi = torch.where(c > math.cos(math.pi - self.m), phi, c - math.sin(math.pi - self.m) * self.m)
        logits = cos.scatter(1, y[:, None], phi) * self.s
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()
