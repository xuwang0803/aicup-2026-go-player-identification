"""候選池自我測驗：在第六版（第五版＋開局習慣 γ2）上加入新的分類頭組，和第六版成對比較。
新分類頭的分數來自 selftest_head.py --save_heads 的輸出（鍵「頭|步數|池|抽樣|盤數」）。每組：各分類頭分數每題標準化後平均，再標準化，乘 γ 加進去。
開局習慣的分數第一次算完會存到 runs/opening_S.npz，之後直接讀。
用法: python -I experiments/selftest_v6add.py runs/heads_mid.npz [更多 npz] --groups "Mid=Mid;MidAll=MidAll" [--gammas 0.5,1,2,3]
"""
import argparse
import os
import sys

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np

from cache import load_cache
from opening import opening_scores
from selftest_open import KS, V5, qscore, rz

OPEN_CACHE = 'runs/opening_S.npz'


def splits(idx, draws):
    out = {}
    for p in ['public', 'private']:
        cand = idx[(idx.pool == p) & (idx.kind == 'cand')]
        prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
        for d in range(draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow]
            for k in KS:
                out[p, d, k] = ([list(prow[i][perms[i][k:]]) for i in range(600)], [list(prow[i][perms[i][:k]]) for i in range(600)])
    return out


def v6_scores(draws=3):
    """回傳 {(池, 抽樣, 盤數): 第六版的分數矩陣}。"""
    idx, _, moves = load_cache('data/cache/tests_1111')
    sp = splits(idx, draws)
    if os.path.exists(OPEN_CACHE):
        with np.load(OPEN_CACHE) as z:
            O = {key: z[f'{key[0]}|{key[1]}|{key[2]}'] for key in sp}
    else:
        O = {key: rz(opening_scores(idx, moves, cg, qg)) for key, (cg, qg) in sp.items()}
        np.savez(OPEN_CACHE, **{f'{p}|{d}|{k}': v for (p, d, k), v in O.items()})
    B = np.load('runs/base_v4_S.npz')
    H = {}
    for p_ in ['runs/heads_phase.npz', 'runs/heads_late.npz']:
        with np.load(p_) as h:
            H.update({k: h[k] for k in h.files})
    out = {}
    for (p, d, k) in sp:
        S = B[f'{p}|{d}|{k}'].astype(np.float64)
        for gm, hs in V5.values():
            S = S + gm * rz(sum(rz(H[f'{h}|1500|{p}|{d}|{k}'].astype(np.float64)) for h in hs) / len(hs))
        out[p, d, k] = S + 2 * O[p, d, k]
    return out


def report(res, units, ref_label):
    arr = {lab: np.stack([np.concatenate([v[p, d, k] for k in KS]) for p, d in units]) for lab, v in res.items()}
    qsize = np.repeat(KS, 600)
    ref = arr[ref_label]
    nd = len(units) // 2
    for lab, a in arr.items():
        diff = a - ref
        u = diff.mean(1)
        print(f'{lab}: 分數 {a.mean():.4f} 差 {diff.mean():+.4f}（標準誤 {u.std(ddof=1) / np.sqrt(len(u)):.4f}，{int((u > 0).sum())}／{len(u)}；'
              f'public {diff[:nd].mean():+.4f}、private {diff[nd:].mean():+.4f}；每題 1／2／3／5 盤 '
              + '／'.join(f'{diff[:, qsize == s].mean():+.4f}' for s in KS) + '）', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('heads', nargs='+')
    ap.add_argument('--groups', required=True)
    ap.add_argument('--gammas', default='0.5,1,2,3')
    ap.add_argument('--ckpt', default='1500')
    ap.add_argument('--draws', type=int, default=3)
    args = ap.parse_args()
    S6 = v6_scores(args.draws)
    H = {}
    for f in args.heads:
        with np.load(f) as h:
            H.update({k: h[k] for k in h.files})
    groups = [(g.split('=')[0], g.split('=')[1].split(',')) for g in args.groups.split(';')]
    res = {'第六版': {key: qscore(S) for key, S in S6.items()}}
    for (p, d, k), S in S6.items():
        for name, hs in groups:
            Z = rz(sum(rz(H[f'{h}|{args.ckpt}|{p}|{d}|{k}'].astype(np.float64)) for h in hs) / len(hs))
            res.setdefault(f'{name} 單獨', {})[p, d, k] = qscore(Z)
            for gm in [float(x) for x in args.gammas.split(',')]:
                res.setdefault(f'+{name} γ{gm:g}', {})[p, d, k] = qscore(S + gm * Z)
    units = [(p, d) for p in ['public', 'private'] for d in range(args.draws)]
    print(f'{len(units)} 個單位；差＝對第六版（第五版＋開局習慣 γ2）的成對差')
    report(res, units, '第六版')


if __name__ == '__main__':
    main()
