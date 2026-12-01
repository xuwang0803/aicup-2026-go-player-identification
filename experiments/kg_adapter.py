"""第 3 關：用訓練玩家練「KataGo 主幹特徵 → 認人向量」的轉換層，再把新題窗口轉成 256 維，存成 runs/win 格式。
輸入：experiments/kg_trunk_train.py 的輸出（emb.npy：手數×1152 float16，層順序 b5、b11、最後一層；meta.npz）。
模型：每維標準化（訓練窗口、第 7 手以後的統計）→ Linear 1152→1024 → GELU → Linear 1024→256；每段 M 個窗口的輸出平均 → AAM（s30、m0.2），
類別是訓練玩家。取樣和 v2 的同一盤分段相同：每步 P 位玩家、每人隨機一盤、該盤隨機 M 個窗口。訓練玩家和新題候選不是同一批人，題目盤完全不參與。
套用：新題窗口用 runs/win/kg_r1d_b5.npz、kg_r1d_b11.npz、kg_r1d.npz（原始、未標準化）依同樣順序串接，用訓練集的統計標準化後轉換。
用法: python -I -X utf8 experiments/kg_adapter.py --train_dir runs/kgtrain_p3000g8[,另一批…] --out_win runs/win/kgAd.npz [--steps 20000]
（多批時各批的玩家不可重複；只用第 7 手以後的窗口。11/13 第一次只用一批，產生 runs/win/kgAd.npz。）
--ap 權重：每步改成「每位玩家抽 8 盤、每盤 M 個窗口」，AAM 用每盤一段；另加照出題方式的角度原型損失（前 k 盤當題目、其餘當資料，
  k 輪流取 1、2、3、5；題目與資料各自把盤向量平均後算 cos，乘可學的尺度加偏移，對同一步的其他玩家做交叉熵）。預設 0＝原本的練法。
--apply：套用時讀的新題窗口檔（逗號分隔、順序要和訓練特徵的層順序相同），預設是原始特徵的三層；殘差版改傳 kg_r1d_res_*.npz。
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kgx_A_heads import load_emb
from model_v2 import AAMSoftmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', required=True)
    ap.add_argument('--out_win', required=True)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--P', type=int, default=256)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--hid', type=int, default=1024)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mem', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ap', type=float, default=0.0)
    ap.add_argument('--apply', default='runs/win/kg_r1d_b5.npz,runs/win/kg_r1d_b11.npz,runs/win/kg_r1d.npz')
    args = ap.parse_args()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    parts = []  # 可以一次讀多批（--train_dir 逗號分隔；各批玩家不重複）
    for d in args.train_dir.split(','):
        meta = np.load(os.path.join(d, 'meta.npz'), allow_pickle=True)
        n = int(meta['n'])
        keep = np.flatnonzero(meta['k'][:n].astype(np.int64) >= 7)
        parts.append((os.path.join(d, 'emb.npy'), n, keep, meta['row'][keep], meta['player'].astype(str)[keep]))
        print(f'{d}：訓練窗口 {n:,} 個，第 7 手以後 {len(keep):,} 個', flush=True)
    t0 = time.time()
    total = sum(len(p[2]) for p in parts)
    D = np.load(parts[0][0], mmap_mode='r').shape[1]
    Xk = np.empty((total, D), np.float16)  # 約 total×1152×2 位元組
    pos = 0
    for path, n, keep, _, _ in parts:
        X = np.load(path, mmap_mode='r')
        for s in range(0, len(keep), 500000):
            Xk[pos + s:pos + s + len(keep[s:s + 500000])] = X[keep[s:s + 500000]]
        pos += len(keep)
    rowk = np.concatenate([p[3] for p in parts])
    plk = np.concatenate([p[4] for p in parts])
    assert len(set().union(*[set(np.unique(p[4])) for p in parts])) == sum(len(np.unique(p[4])) for p in parts), '各批的玩家有重複'
    mu = np.zeros(Xk.shape[1], np.float64)
    sq = np.zeros(Xk.shape[1], np.float64)
    for s in range(0, len(Xk), 200000):
        c = Xk[s:s + 200000].astype(np.float64)
        mu += c.sum(0)
        sq += (c * c).sum(0)
    mu /= len(Xk)
    sd = np.sqrt(np.maximum(sq / len(Xk) - mu * mu, 1e-8)) + 1e-4
    print(f'  讀入與統計 {time.time() - t0:.0f} 秒', flush=True)
    gstart = np.flatnonzero(np.r_[True, rowk[1:] != rowk[:-1]])  # 同一盤的窗口是連續的；編號一換就是下一盤
    gend = np.append(gstart[1:], len(rowk))
    games = rowk[gstart]
    assert len(np.unique(games)) == len(games), '同一盤的窗口沒有連在一起'
    gplayer = plk[gstart]
    players, gcls = np.unique(gplayer, return_inverse=True)
    pgames = [np.flatnonzero(gcls == c) for c in range(len(players))]
    print(f'  {len(players):,} 位玩家、{len(games):,} 盤', flush=True)
    mu_t = torch.from_numpy(mu.astype(np.float32)).to(dev)
    sd_t = torch.from_numpy(sd.astype(np.float32)).to(dev)
    f = nn.Sequential(nn.Linear(Xk.shape[1], args.hid), nn.GELU(), nn.Linear(args.hid, args.dim)).to(dev)
    head = AAMSoftmax(args.dim, len(players), s=30.0, m=0.2).to(dev)
    params = list(f.parameters()) + list(head.parameters())
    G = 8 if args.ap > 0 else 1  # 每位玩家每步幾盤
    if args.ap > 0:
        apw = nn.Parameter(torch.tensor(10.0, device=dev))
        apb = nn.Parameter(torch.tensor(-5.0, device=dev))
        params += [apw, apb]
        tgt = torch.arange(args.P, device=dev)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps)))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        y = rng.choice(len(players), args.P, replace=False)
        if G == 1:
            g = np.array([pgames[c][rng.integers(len(pgames[c]))] for c in y])[:, None]
        else:
            g = np.stack([rng.choice(pgames[c], G, replace=len(pgames[c]) < G) for c in y])
        st, ln = gstart[g], gend[g] - gstart[g]
        widx = (st[..., None] + (rng.random((args.P, G, args.M)) * ln[..., None]).astype(np.int64)).ravel()
        xb = (torch.from_numpy(Xk[widx]).to(dev).float() - mu_t) / sd_t
        seg = f(xb).view(args.P, G, args.M, -1).mean(2)
        loss, acc = head(seg.reshape(args.P * G, -1), torch.from_numpy(np.repeat(y, G)).to(dev))
        if G > 1:
            kq = (1, 2, 3, 5)[step % 4]
            q, s = F.normalize(seg[:, :kq].mean(1)), F.normalize(seg[:, kq:].mean(1))
            loss = loss + args.ap * F.cross_entropy(apw.clamp_min(1e-3) * (q @ s.T) + apb, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f'  step {step:,} loss {loss.item():.3f} 訓練準確率 {acc.item():.3f}（{(time.time() - t0) / 60:.1f} 分）', flush=True)
    del Xk
    torch.save({'f': f.state_dict(), 'mu': mu, 'sd': sd, 'args': vars(args), 'players': players}, os.path.splitext(args.out_win)[0] + '_adapter.pt')
    # 套用到新題窗口
    srcs = args.apply.split(',')
    metas = []
    for p in srcs:
        with np.load(p, allow_pickle=True) as d:
            metas.append({k: d[k] for k in ['row', 'k', 'key']})
    for m in metas[1:]:
        assert all(np.array_equal(metas[0][k], m[k]) for k in ['row', 'k', 'key'])
    embs = [load_emb(p) for p in srcs]  # 不壓縮的 npz 直接 memmap，避免每次切片都整個重讀
    N = len(metas[0]['row'])
    out = np.empty((N, args.dim), np.float16)
    f.eval()
    with torch.no_grad():
        for s in range(0, N, 65536):
            xb = torch.from_numpy(np.concatenate([np.asarray(e[s:s + 65536]) for e in embs], 1)).to(dev).float()
            out[s:s + len(xb)] = f((xb - mu_t) / sd_t).half().cpu().numpy()
    np.savez(args.out_win, emb=out, row=metas[0]['row'], k=metas[0]['k'], key=metas[0]['key'], ckpt=os.path.splitext(args.out_win)[0] + '_adapter.pt')
    print(f'已存 {args.out_win}（{N:,} 個窗口 × {args.dim} 維）', flush=True)


if __name__ == '__main__':
    main()
