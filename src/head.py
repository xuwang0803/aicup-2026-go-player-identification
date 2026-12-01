"""候選分類頭（正式提交用）：每一池各自在固定的每手向量（experiments/embed_windows.py 的輸出）上，
訓練本池 600 位候選的 AAM-softmax 分類頭（s=30、m=0.2，權重用每位候選全部 10 盤的平均向量初始化；
每步 64 位候選 × 各取一盤的 16 手平均），再算本池題目的 cos 分數（題目所有窗口平均向量對分類頭權重）。
兩池完全分開（官方 Q10：候選池可自行決定怎麼使用，但 Public 和 Private 不得混用）；題目盤不參與訓練。
做法和 experiments/selftest_head.py 相同（那支是自我測驗版：資料盤＝10−k 盤）。
輸出格式同 src/ttf.py（S_<池>、q_<池>、c_<池>），給 src/predict2.py --ttf。
用法: python -I src/head.py --win runs/win/<模型>.npz --out runs/head/<模型>.npz [--steps 1000] [--k_to 40]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

from cache import load_cache
from model_v2 import AAMSoftmax


def train_head(emb, start, end, cg, qg, steps=1000, lr=3e-3, P=64, M=16, s=30.0, m=0.2, seed=0):
    """emb：每個窗口的向量（GPU）；start／end：每盤棋在 emb 裡的窗口範圍；cg：每位候選的訓練盤；qg：每題的盤。回傳 (題數, 候選數) 的 cos。"""
    dev = emb.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nC = len(cg)

    def means(groups):
        ids = [np.concatenate([np.arange(start[r], end[r]) for r in g]) for g in groups]
        own = np.concatenate([np.full(len(x), i) for i, x in enumerate(ids)])
        acc = torch.zeros(len(groups), emb.shape[1], device=dev)
        acc.index_add_(0, torch.from_numpy(own).to(dev), emb[torch.from_numpy(np.concatenate(ids)).to(dev)].float())
        return acc / torch.bincount(torch.from_numpy(own).to(dev), minlength=len(groups)).clamp_min(1)[:, None]

    head = AAMSoftmax(emb.shape[1], nC, s=s, m=m).to(dev)
    with torch.no_grad():
        head.W.copy_(F.normalize(means(cg)))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    warm = min(100, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    lens = end - start
    games = [[r for r in g if lens[r] > 0] for g in cg]  # 這個手數範圍內沒有窗口的盤（太短）不拿來取樣
    valid = np.array([i for i, g in enumerate(games) if g])
    ng = np.array([max(len(g), 1) for g in games])
    G = np.zeros((nC, ng.max()), np.int64)
    for i, g in enumerate(games):
        G[i, :len(g)] = g
    for _ in range(steps):
        y = rng.choice(valid, P, replace=False)
        gsel = G[y, (rng.random(P) * ng[y]).astype(np.int64)]
        st, ln = start[gsel], end[gsel] - start[gsel]
        widx = st[:, None] + (rng.random((P, M)) * ln[:, None]).astype(np.int64)
        seg = emb[torch.from_numpy(widx.ravel()).to(dev)].float().view(P, M, -1).mean(1)
        loss, _ = head(seg, torch.from_numpy(y).to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return (F.normalize(means(qg)) @ F.normalize(head.W).T).cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default='data/cache/tests_1111')
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--k_to', type=int, default=0)  # 只用到第幾手之前的窗口（0＝到終局；開局專練模型用 40）
    ap.add_argument('--k_from', type=int, default=7)  # 從第幾手起的窗口
    args = ap.parse_args()
    idx = load_cache(args.cache)[0]
    w = np.load(args.win, allow_pickle=True)
    assert (w['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), '窗口向量和快取的棋局順序對不上'
    row, kk = w['row'], w['k'].astype(np.int64)
    keep = (kk >= args.k_from) & ((kk < args.k_to) if args.k_to else True)
    row = row[keep]
    emb = torch.from_numpy(w['emb'][keep]).to('cuda')
    r_all = np.arange(len(idx))
    start, end = np.searchsorted(row, r_all), np.searchsorted(row, r_all, side='right')
    out = {'win': args.win, 'cfg': json.dumps(vars(args))}
    for pool in ['public', 'private']:
        sub = idx[idx.pool == pool]
        cand = sub[sub.kind == 'cand']
        ckeys = list(dict.fromkeys(cand.key))
        cg = [cand.index[cand.key == c].to_numpy() for c in ckeys]
        qry = sub[sub.kind == 'query']
        qkeys = list(dict.fromkeys(qry.key))
        qg = [qry.index[qry.key == q].to_numpy() for q in qkeys]
        assert not set(np.concatenate(cg).tolist()) & set(np.concatenate(qg).tolist())
        out[f'S_{pool}'] = train_head(emb, start, end, cg, qg, args.steps, args.lr)
        out[f'q_{pool}'] = np.array(qkeys)
        out[f'c_{pool}'] = np.array(ckeys)
        print(f'{pool}：候選 {len(cg)} 位、題目 {len(qg)} 題完成', flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)
    print('已存到', args.out)


if __name__ == '__main__':
    main()
