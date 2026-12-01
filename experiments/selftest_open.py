"""候選池自我測驗：開局落點習慣（原始座標，不做對稱轉換）加進第五版有沒有幫助。
每盤取目標玩家前 T 手的落點；候選 c 在第 t 手（同顏色）的落點分布＝本池候選資料盤的次數，往全池分布平滑（強度 β）。
題目分數＝題目各盤前 T 手在候選分布下的 log 機率總和；每題標準化後乘 γ 加進第五版（重建方式和 selftest_kg.py 相同）。
統計只用本池候選資料盤（官方 Q10），題目盤不參與。
用法: python -I experiments/selftest_open.py [--draws 3]
"""
import argparse
import sys

sys.path.insert(0, 'src')
import numpy as np
import pandas as pd

from cache import load_cache

KS = [1, 2, 3, 5]
TOP_W = np.exp(-np.arange(5))
V5 = {'E17': (3, ['sgE17']), 'sg': (4, ['sg', 'sg12', 'sg11', 'sg13', 'sg14', 'sg15']),
      'C6': (2, ['sgC', 'sg12C', 'sg11C', 'sg13C', 'sg14C', 'sg15C'])}
TMAX = 5


def rz(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def qscore(S):
    t = S[np.arange(len(S)), np.arange(len(S))]
    r = (S > t[:, None]).sum(1)
    return np.where(r < 5, TOP_W[np.minimum(r, 4)], 0.0)


def open_scores(first, isw, cg, qg, T, beta):
    """first：每盤目標玩家前 TMAX 手的落點（不足補 -1）；isw：目標是不是白棋。回傳 (題數, 候選數)。"""
    enroll = np.concatenate(cg)
    S = np.zeros((len(qg), len(cg)))
    for t in range(T):
        for c in (False, True):
            e = enroll[(isw[enroll] == c) & (first[enroll, t] >= 0)]
            pop = (np.bincount(first[e, t], minlength=361) + 0.5) / (len(e) + 0.5 * 361)
            cnt = np.zeros((len(cg), 361))
            for i, g in enumerate(cg):
                g = g[(isw[g] == c) & (first[g, t] >= 0)]
                np.add.at(cnt[i], first[g, t], 1)
            P = np.log((cnt + beta * pop[None, :]) / (cnt.sum(1, keepdims=True) + beta))
            for j, g in enumerate(qg):
                g = g[(isw[g] == c) & (first[g, t] >= 0)]
                if len(g):
                    S[j] += P[:, first[g, t]].sum(1)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=3)
    args = ap.parse_args()
    idx, _, moves = load_cache('data/cache/tests_1111')
    n = len(idx)
    isw = (idx.color.values == 'W')
    first = np.full((n, TMAX), -1, np.int64)
    for r in range(n):
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        m = moves[off:off + min(nm, 2 * TMAX + 2)].astype(np.int64)
        mine = m[(m >= 361) == isw[r]] % 361
        first[r, :min(TMAX, len(mine))] = mine[:TMAX]
    B = np.load('runs/base_v4_S.npz')
    H = {}
    for p_ in ['runs/heads_phase.npz', 'runs/heads_late.npz']:
        with np.load(p_) as h:
            H.update({k: h[k] for k in h.files})
    res = {}
    for p in ['public', 'private']:
        cand = idx[(idx.pool == p) & (idx.kind == 'cand')]
        prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
        for d in range(args.draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow]
            for k in KS:
                cg = [prow[i][perms[i][k:]] for i in range(600)]
                qg = [prow[i][perms[i][:k]] for i in range(600)]
                S5 = B[f'{p}|{d}|{k}'].astype(np.float64)
                for gm, hs in V5.values():
                    S5 = S5 + gm * rz(sum(rz(H[f'{h}|1500|{p}|{d}|{k}'].astype(np.float64)) for h in hs) / len(hs))
                res.setdefault('第五版', {})[p, d, k] = qscore(S5)
                for T in [1, 2, 3, 5]:
                    for beta in [1.0, 4.0]:
                        So = rz(open_scores(first, isw, cg, qg, T, beta))
                        res.setdefault(f'前{T}手 β{beta:g} 單獨', {})[p, d, k] = qscore(So)
                        for gm in [0.25, 0.5, 1]:
                            res.setdefault(f'+前{T}手 β{beta:g} γ{gm}', {})[p, d, k] = qscore(S5 + gm * So)
            print(f'{p} 第 {d + 1} 次抽樣完成', flush=True)
    units = [(p, d) for p in ['public', 'private'] for d in range(args.draws)]
    arr = {lab: np.stack([np.concatenate([v[p, d, k] for k in KS]) for p, d in units]) for lab, v in res.items()}
    qsize = np.repeat(KS, 600)
    ref = arr['第五版']
    out = []
    for lab, a in arr.items():
        diff = a - ref
        u = diff.mean(1)
        out.append((lab, a.mean(), *[a[:, qsize == s].mean() for s in KS], diff.mean(), u.std(ddof=1) / np.sqrt(len(u)),
                    int((u > 0).sum()), *[diff[:, qsize == s].mean() for s in KS]))
    df = pd.DataFrame(out, columns=['設定', '分數', '1盤', '2盤', '3盤', '5盤', '差', '標準誤', '較高單位'] + [f'差{s}盤' for s in KS])
    pd.set_option('display.width', 250, 'display.max_rows', 100, 'display.float_format', lambda x: f'{x:.4f}')
    print(f'\n{len(units)} 個單位；差＝對第五版的成對差')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
