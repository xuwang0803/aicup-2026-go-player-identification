"""候選池自我測驗：在固定的每手向量（experiments/embed_windows.py）上訓練「本池候選分類頭」，再和第四版合併。
分類頭：AAM-softmax（600 類，s=30、m=0.2），權重用每位候選資料盤的平均向量初始化；每步 P 位候選 × 各取一盤資料盤的 M 手平均。
題目分數＝題目所有窗口平均向量（單位化）對分類頭權重（單位化）的 cos。每池只用自己的候選資料盤（官方 Q10），題目盤不參與訓練。
抽樣和 selftest*.py 相同（rng=default_rng(d)，每人 10 盤打亂，前 k 盤當題目）。第四版的完整分數來自 runs/base_v4_S.npz。
合併：S = 第四版 + γ × 每題標準化（各模型分類頭分數各自每題標準化後平均）。
用法: python -I experiments/selftest_head.py [--models sg=v2_sg36k,...] [--steps 1500] [--ckpts 500,1000,1500] [--lr 3e-3] [--dump runs/dump_head.npz]
"""
import argparse
import math
import sys

sys.path.insert(0, 'src')
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cache import load_cache
from model_v2 import AAMSoftmax

KS = [1, 2, 3, 5]
POOLS = ['public', 'private']
TOP_W = np.exp(-np.arange(5))
DEFAULT = ('P=v2_pc36k,sg=v2_sg36k,sg12=v2_sg_s12,sg11=v2_sg_s11,sg13=v2_sg_s13,sg14=v2_sg_s14,'
           'M32=v2_sgM32_s20,sgE17=v2_sgE17_s22,sg15=v2_sg_s15')


def rz(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def qscore(S):
    t = S[np.arange(len(S)), np.arange(len(S))]
    r = (S > t[:, None]).sum(1)
    return np.where(r < 5, TOP_W[np.minimum(r, 4)], 0.0)


def group_index(groups, start, end):
    ids = [np.concatenate([np.arange(start[r], end[r]) for r in g]) for g in groups]
    own = np.concatenate([np.full(len(x), i) for i, x in enumerate(ids)])
    return np.concatenate(ids), own


def train_head(emb, start, end, cg, qg, steps, ckpts, lr, P, M, s, m, seed, k_to=None):
    """回傳 {檢查點: (題數, 候選數) 的 cos 分數}。k_to：只用到第幾手的窗口（開局專練模型用 40）。"""
    dev = emb.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nC = len(cg)

    def means(groups):
        ids, own = group_index(groups, start, end)
        acc = torch.zeros(len(groups), emb.shape[1], device=dev)
        acc.index_add_(0, torch.from_numpy(own).to(dev), emb[torch.from_numpy(ids).to(dev)].float())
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
    Qn = F.normalize(means(qg))
    out = {}
    for step in range(1, steps + 1):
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
        if step in ckpts:
            with torch.no_grad():
                out[step] = (Qn @ F.normalize(head.W).T).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=DEFAULT)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--ckpts', default='500,1000,1500')
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--P', type=int, default=64)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--s', type=float, default=30.0)
    ap.add_argument('--m', type=float, default=0.2)
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--base', default='runs/base_v4_S.npz')
    ap.add_argument('--dump', default='')
    ap.add_argument('--save_heads', default='')  # 另存每個分類頭在每個（池, 抽樣, 盤數）的分數矩陣（float16），給 head_fuse.py 離線找組合
    ap.add_argument('--seed', type=int, default=0)  # 分類頭訓練的隨機種子（抽樣順序）；試「同一模型多練幾顆再平均」用
    args = ap.parse_args()
    ckpts = sorted({int(c) for c in args.ckpts.split(',')} | {args.steps})
    models, rngs = [], {}
    for kv in args.models.split(','):  # 短名=資料夾[:起手-止手]（止手留空＝到終局）
        name, rest = kv.split('=')
        folder, _, r = rest.partition(':')
        models.append((name, folder))
        if r:
            a_, b_ = r.split('-')
            rngs[name] = (int(a_), int(b_) if b_ else None)
        elif name == 'sgE17':
            rngs[name] = (7, 40)
    dev = torch.device('cuda')

    idx = load_cache('data/cache/tests_1111')[0]
    cand = {p: idx[(idx.pool == p) & (idx.kind == 'cand')] for p in POOLS}
    prow = {p: [g.index.to_numpy() for _, g in cand[p].groupby('key', sort=False)] for p in POOLS}
    units = [(p, d) for p in POOLS for d in range(args.draws)]
    splits = {}
    for p in POOLS:
        for d in range(args.draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow[p]]
            for k in KS:
                splits[p, d, k] = ([prow[p][i][perms[i][k:]] for i in range(600)], [prow[p][i][perms[i][:k]] for i in range(600)])

    S_head = {}
    for name, folder in models:
        w = np.load(f'runs/win/{folder}.npz', allow_pickle=True)
        assert (w['key'].astype(str) == idx.key.to_numpy(dtype=str)).all()
        row, kk = w['row'], w['k'].astype(np.int64)
        lo, hi = rngs.get(name, (7, None))  # 開局專練模型只用第 7～40 手
        keep = (kk >= lo) & ((kk < hi) if hi else True)
        row = row[keep]
        emb = torch.from_numpy(w['emb'][keep]).to(dev)
        r_all = np.arange(len(idx))
        start, end = np.searchsorted(row, r_all), np.searchsorted(row, r_all, side='right')
        for key, (cg, qg) in splits.items():
            for c, S in train_head(emb, start, end, cg, qg, args.steps, ckpts, args.lr, args.P, args.M, args.s, args.m, seed=args.seed).items():
                S_head[name, c, key] = S
        del emb
        torch.cuda.empty_cache()
        print(f'{name} 完成', flush=True)

    if args.save_heads:
        np.savez(args.save_heads, **{f'{n}|{c}|{k[0]}|{k[1]}|{k[2]}': S.astype(np.float16) for (n, c, k), S in S_head.items()})
    B = np.load(args.base)
    names = [n for n, _ in models]
    res = {}

    def put(label, key, S):
        res.setdefault(label, {})[key] = qscore(S)

    for key in splits:
        base = B[f'{key[0]}|{key[1]}|{key[2]}']
        put('第四版', key, base)
        for c in ckpts:
            Z = {n: rz(S_head[n, c, key]) for n in names}
            for n in names:
                put(f'{n} 單獨 s{c}', key, Z[n])
                for g in [1, 2, 4]:
                    put(f'+{n} s{c} γ{g}', key, base + g * Z[n])
            Zall = rz(sum(Z.values()) / len(Z))
            put(f'全部分類頭單獨 s{c}', key, Zall)
            for g in [1, 2, 3, 4, 6, 8]:
                put(f'+全部 s{c} γ{g}', key, base + g * Zall)

    arr = {lab: np.stack([np.concatenate([v[p, d, k] for k in KS]) for p, d in units]) for lab, v in res.items()}
    qsize = np.stack([np.repeat(KS, 600) for _ in units])
    if args.dump:
        np.savez(args.dump, qsize=qsize, **arr)
    ref = arr['第四版']
    out = []
    for lab, a in arr.items():
        diff = a - ref
        u = diff.mean(1)
        out.append((lab, a.mean(), *[a[qsize == s].mean() for s in KS], a[:args.draws].mean(), a[args.draws:].mean(),
                    diff.mean(), u.std(ddof=1) / np.sqrt(len(u)), int((u > 0).sum()), *[diff[qsize == s].mean() for s in KS]))
    df = pd.DataFrame(out, columns=['設定', '分數', '1盤', '2盤', '3盤', '5盤', 'public', 'private', '差', '標準誤', '較高單位'] +
                      [f'差{s}盤' for s in KS])
    pd.set_option('display.width', 250, 'display.max_rows', 300, 'display.max_columns', 30, 'display.float_format', lambda x: f'{x:.4f}')
    print(f'\n每池 600 題 × 4 種盤數、{args.draws} 次抽樣，共 {len(units)} 個單位；差＝對第四版的成對差，標準誤以單位計')
    print(df.sort_values('分數', ascending=False).head(40).to_string(index=False))
    print('\n各模型單獨與單一模型合併（γ2）：')
    print(df[df['設定'].str.contains('單獨|γ2$')].sort_values('設定').to_string(index=False))


if __name__ == '__main__':
    main()
