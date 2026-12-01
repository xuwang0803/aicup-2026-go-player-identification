"""注意力池化認人模型的變體（kg_lm_train.py 的延伸，原檔不動）：在每手 MLP 與統計池化之間可加
--pos 1：依手數（第幾手，每 8 手一格、最多 40 格）的可學嵌入，讓注意力知道是佈局、中盤還是收官；
--tf N：N 層 Transformer 編碼器（pre-norm、8 頭、前饋 2×hid、dropout 0.1），讓每手看到同一盤其他手（西洋棋風格計量的做法）；
--crop 1：訓練時每盤取連續 L 手（不是隨機 L 手），配合 Transformer 保留前後手的關係。
三個選項都是 0 時，網路與訓練流程和 kg_lm_train.py 相同（--sets r1d）。資料、保留玩家、輸出格式也相同：
<out_prefix>_test.npz（sums 第 0 段放盤向量）、<out_prefix>_train.npz（保留玩家的盤向量，layers＝['lm']）、<out_prefix>_model.pt。
用法: python -I -X utf8 experiments/kg_lm3_train.py --out_prefix runs/lm/lmF1 [--pos 1] [--tf 1] [--crop 1] [--more runs/kgtrain_more16s1_res] [--workers 4 --prefetch 8]
（kg_lm2_train.py 的加速版：主執行緒照原順序抽亂數，背景執行緒讀 memmap、保持 float16 到顯示卡才轉 float32；同種子結果和 kg_lm2_train.py 相同。）
"""
import argparse
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch
import torch.nn as nn

from cache import load_cache
from kgx_A_heads import load_emb
from model_v2 import AAMSoftmax

R = 'runs/'
DIRS = [R + 'kgtrain_p3000g8s1_res', R + 'kgtrain_p4000g8s1_res']
LAYERS = ['trunk_after_block5', 'trunk_after_block11', 'trunkfinal']
TEST = [R + f'win/kg_r1d_res_{L}.npz' for L in ['b5', 'b11', 'trunkfinal']]
NB = 40  # 手數分格數（每 8 手一格，第 312 手以後同一格）


def kbucket(k):
    return np.minimum(np.asarray(k) // 8, NB - 1)


class Net(nn.Module):
    def __init__(self, din, hid, dim, drop=0.0, pos=0, tf=0):
        super().__init__()
        if drop > 0:
            self.f = nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop))
        else:
            self.f = nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.pos = nn.Embedding(NB, hid) if pos else None
        if self.pos is not None:
            nn.init.zeros_(self.pos.weight)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, 8, 2 * hid, 0.1, activation='gelu', batch_first=True, norm_first=True),
                                        tf, enable_nested_tensor=False) if tf else None
        self.att = nn.Linear(hid, 1)
        self.out = nn.Linear(2 * hid, dim)

    def forward(self, x, mask, kb):
        """x：(批, 手數, din)；mask：(批, 手數) True＝有效；kb：(批, 手數) 手數分格。"""
        h = self.f(x)
        if self.pos is not None:
            h = h + self.pos(kb)
        if self.tf is not None:
            h = self.tf(h, src_key_padding_mask=~mask)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, 1).unsqueeze(-1)
        mu = (w * h).sum(1)
        sd = torch.sqrt(((w * (h - mu.unsqueeze(1)) ** 2).sum(1)).clamp_min(1e-6))
        return self.out(torch.cat([mu, sd], 1))


def games_of(d):
    with np.load(os.path.join(d, 'meta.npz'), allow_pickle=False) as m:
        row, k, layers = m['row'], m['k'], list(m['layers'].astype(str))
        assert bool(m['resid']) and k.min() >= 7
    assert layers == LAYERS, f'{d} 的層是 {layers}'
    return np.load(os.path.join(d, 'emb.npy'), mmap_mode='r'), row, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_prefix', required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--hold', type=int, default=1000)
    ap.add_argument('--P', type=int, default=128)
    ap.add_argument('--G', type=int, default=2)
    ap.add_argument('--L', type=int, default=96)  # 訓練時每盤取幾手（--crop 0：隨機不放回、照原順序；--crop 1：連續一段）
    ap.add_argument('--hid', type=int, default=512)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mem', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--drop', type=float, default=0.0)
    ap.add_argument('--pos', type=int, default=0)
    ap.add_argument('--tf', type=int, default=0)
    ap.add_argument('--crop', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)  # 讀資料的背景執行緒數
    ap.add_argument('--prefetch', type=int, default=8)  # 預先準備幾批
    ap.add_argument('--more', default='')  # 逗號分隔的額外訓練資料夾（同一批玩家多抽的盤）
    args = ap.parse_args()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    tidx = load_cache('data/cache/train')[0]
    pid_all, col_all = tidx.player_id.to_numpy(dtype=str), tidx.color.to_numpy(dtype=str)
    G, embs, kbs = [], [], []  # G：(資料夾編號, 起, 迄, row)
    for di, d in enumerate(DIRS + list(filter(None, args.more.split(',')))):
        e, row, k = games_of(d)
        st = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        en = np.append(st[1:], len(row))
        embs.append(e)
        kbs.append(kbucket(k))
        G += [(di, int(a), int(b), int(r)) for a, b, r in zip(st, en, row[st])]
    grow = np.array([g[3] for g in G])
    gpl = pid_all[grow]
    players = np.unique(gpl)
    hold = set(rng.choice(players, args.hold, replace=False))
    tr_players = np.array([p for p in players if p not in hold])
    cls = {p: i for i, p in enumerate(tr_players)}
    pg = [[] for _ in tr_players]
    for gi, p in enumerate(gpl):
        if p in cls:
            pg[cls[p]].append(gi)
    hold_games = [gi for gi, p in enumerate(gpl) if p in hold]
    print(f'訓練玩家 {len(tr_players):,} 位（{sum(map(len, pg)):,} 盤）、保留 {len(hold):,} 位（{len(hold_games):,} 盤）；'
          f'pos {args.pos}、tf {args.tf}、crop {args.crop}、hid {args.hid}、步數 {args.steps:,}', flush=True)
    samp = np.concatenate([np.asarray(embs[G[gi][0]][G[gi][1]:G[gi][2]], dtype=np.float32) for gi in rng.choice(np.concatenate(pg), 600, replace=False)])
    mu = torch.from_numpy(samp.mean(0)).to(dev)
    sd = torch.from_numpy(samp.std(0) + 1e-4).to(dev)
    net = Net(samp.shape[1], args.hid, args.dim, args.drop, args.pos, args.tf).to(dev)
    head = AAMSoftmax(args.dim, len(tr_players), s=30.0, m=0.2).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps)))

    def pack(xs, bs):
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T, xs[0].shape[1]), np.float32)
        M = np.zeros((len(xs), T), bool)
        B = np.zeros((len(xs), T), np.int64)
        for i, (x, b) in enumerate(zip(xs, bs)):
            X[i, :len(x)] = x
            M[i, :len(x)] = True
            B[i, :len(x)] = b
        Mt = torch.from_numpy(M).to(dev)
        Xt = (torch.from_numpy(X).to(dev) - mu) / sd
        return Xt * Mt.unsqueeze(-1), Mt, torch.from_numpy(B).to(dev)

    def plan():
        """主執行緒依序抽亂數（玩家、盤、每盤取哪幾手），順序和 kg_lm2_train.py 的 batch() 完全相同。"""
        y = rng.choice(len(tr_players), args.P, replace=False)
        gids = [pg[c][j] for c in y for j in rng.choice(len(pg[c]), args.G, replace=False)]
        sels = []
        for gi in gids:
            di, a, b, _ = G[gi]
            n = b - a
            if args.L and n > args.L:
                if args.crop:
                    s = int(rng.integers(0, n - args.L + 1))
                    sels.append(np.arange(s, s + args.L))
                else:
                    sels.append(np.sort(rng.choice(n, args.L, replace=False)))
            else:
                sels.append(None)
        return y, gids, sels

    def load(gids, sels):
        """背景執行緒讀 memmap，保持 float16（到顯示卡上才轉 float32，數值和先轉相同）。"""
        xs, bs = [], []
        for gi, sel in zip(gids, sels):
            di, a, b, _ = G[gi]
            x, kb = np.asarray(embs[di][a:b]), kbs[di][a:b]
            if sel is not None:
                x, kb = x[sel], kb[sel]
            xs.append(x)
            bs.append(kb)
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T, xs[0].shape[1]), np.float16)
        M = np.zeros((len(xs), T), bool)
        B = np.zeros((len(xs), T), np.int64)
        for i, (x, kb) in enumerate(zip(xs, bs)):
            X[i, :len(x)] = x
            M[i, :len(x)] = True
            B[i, :len(x)] = kb
        return X, M, B

    pool = ThreadPoolExecutor(args.workers)
    queue = deque()
    for _ in range(min(args.prefetch, args.steps)):
        y_, g_, s_ = plan()
        queue.append((y_, pool.submit(load, g_, s_)))
    net.train()
    for step in range(1, args.steps + 1):
        y, fut = queue.popleft()
        if step + len(queue) < args.steps:
            y_, g_, s_ = plan()
            queue.append((y_, pool.submit(load, g_, s_)))
        Xn, Mn, Bn = fut.result()
        M = torch.from_numpy(Mn).to(dev)
        X = ((torch.from_numpy(Xn).to(dev).float() - mu) / sd) * M.unsqueeze(-1)
        B = torch.from_numpy(Bn).to(dev)
        emb = net(X, M, B)
        loss, acc = head(emb, torch.from_numpy(np.repeat(y, args.G)).to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f'  step {step:,} loss {loss.item():.3f} 訓練準確率 {acc.item():.3f}（{(time.time() - t0) / 60:.1f} 分）', flush=True)
    pool.shutdown()
    net.eval()
    torch.save({'net': net.state_dict(), 'mu': mu.cpu().numpy(), 'sd': sd.cpu().numpy(), 'args': vars(args), 'hold': sorted(hold)}, args.out_prefix + '_model.pt')

    def embed_groups(get, n_groups, bs=64):
        out = np.zeros((n_groups, args.dim), np.float32)
        with torch.no_grad():
            for s in range(0, n_groups, bs):
                xb = [get(i) for i in range(s, min(s + bs, n_groups))]
                X, M, B = pack([x for x, _ in xb], [b for _, b in xb])
                out[s:s + len(xb)] = net(X, M, B).cpu().numpy()
        return out

    hg = np.array(hold_games)
    Eh = embed_groups(lambda i: (np.asarray(embs[G[hg[i]][0]][G[hg[i]][1]:G[hg[i]][2]], dtype=np.float32), kbs[G[hg[i]][0]][G[hg[i]][1]:G[hg[i]][2]]), len(hg))
    hrow = grow[hg]
    o = np.argsort(hrow)
    np.savez(args.out_prefix + '_train.npz', mean=Eh[o][:, None, :], cnt=np.array([G[g][2] - G[g][1] for g in hg])[o], row=hrow[o],
             player=pid_all[hrow[o]], color=col_all[hrow[o]], src=np.array([G[g][0] for g in hg])[o], layers=np.array(['lm']))
    print(f'保留玩家 {len(hg):,} 盤的盤向量已存（{(time.time() - t0) / 60:.1f} 分）', flush=True)
    metas = []
    for p in TEST:
        with np.load(p, allow_pickle=False) as d:
            metas.append({k: d[k] for k in ['row', 'k', 'key']})
    for m in metas[1:]:
        assert all(np.array_equal(metas[0][k], m[k]) for k in ['row', 'k', 'key'])
    te = [load_emb(p) for p in TEST]
    row, k, key = metas[0]['row'].astype(np.int64), metas[0]['k'].astype(np.int64), metas[0]['key']
    use = np.flatnonzero(k >= 7)
    gs = np.flatnonzero(np.r_[True, row[use][1:] != row[use][:-1]])
    ge = np.append(gs[1:], len(use))
    assert np.array_equal(row[use][gs], np.arange(len(key))), '新題每盤都要有第 7 手以後的窗口'
    kb_t = kbucket(k)

    def get_test(i):
        ii = use[gs[i]:ge[i]]
        x = np.concatenate([np.asarray(e[ii[0]:ii[-1] + 1], dtype=np.float32)[ii - ii[0]] for e in te], 1)
        return x, kb_t[ii]
    Et = embed_groups(get_test, len(key))
    sums = np.zeros((len(key), 3, args.dim))
    sums[:, 0] = Et
    cnt = np.zeros((len(key), 3), np.int64)
    cnt[:, 0] = 1
    np.savez(args.out_prefix + '_test.npz', sums=sums, cnt=cnt, key=key, src=np.array(','.join(TEST)))
    print(f'新題 {len(key):,} 盤的盤向量已存；全部耗時 {(time.time() - t0) / 60:.1f} 分', flush=True)


if __name__ == '__main__':
    main()
