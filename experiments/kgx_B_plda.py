"""軌道 B：KataGo 主幹特徵的「每盤平均向量＋PLDA」，存成 selftest_v9add.py 讀得懂的分數矩陣（鍵「名稱|1500|池|抽樣|k」，600 題 × 600 候選）。
每盤向量來自 kgx_B_feats.py 的每段加總（第 7 手以後）：
  --mode all：第 7 手以後全部窗口的平均（kgB_plda）
  --mode phase：第 7～39、40～99、100 手以後三段各自平均再串接（某段沒有手時用整盤平均，同 src/kgfeat.py），即 kgB_phase
每個（池, 抽樣, k）只用該池資料盤（cg）估統計量，題目盤（qg）不參與：
  每維標準化（資料盤每盤向量的平均、標準差）→ 主成分降到 --pca 維（資料盤每盤向量的共變異數；--whiten 時每維除以標準差）
  → src/plda.py 的 fit（資料盤、玩家＝候選、依顏色扣平均，alpha）、transform、scores（考慮候選盤數與題目盤數）。
另印單獨分數（qscore 平均，2 池 × 3 次抽樣 × k＝1、2、3、5）。
用法: python -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_raw.npz --mode all --pca 128 --alpha 0.1 --name kgB_plda --out runs/kgx_B_plda.npz
"""
import argparse
import os
import sys
import time

for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_v, '4')
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np

import plda
from cache import load_cache
from selftest_open import KS, qscore
from selftest_v6add import splits


def game_vectors(feat, mode):
    """回傳 (快取盤數, 維度) 的每盤向量。"""
    with np.load(feat) as f:
        sums, cnt = f['sums'], f['cnt'].astype(np.float64)
    assert (cnt.sum(1) > 0).all(), '有盤在第 7 手以後沒有窗口'
    allm = sums.sum(1) / cnt.sum(1)[:, None]
    if mode == 'all':
        return allm
    ph = np.where(cnt[:, :, None] > 0, sums / np.maximum(cnt, 1)[:, :, None], allm[:, None, :])
    return ph.reshape(len(ph), -1)


def plda_component(X, keys, col, cg, qg, pca, alpha, whiten, tied=False):
    """只用資料盤（cg）估所有統計量，回傳 (題數, 候選數) 的 PLDA 對數機率。tied：transform 之後改用黑白共享身分的模型計分（plda.fit_tied）。"""
    enroll = np.concatenate([np.asarray(g) for g in cg])
    used = np.unique(np.concatenate([enroll] + [np.asarray(g) for g in qg]))
    mu, sd = X[enroll].mean(0), X[enroll].std(0) + 1e-9
    Z = (X[used] - mu) / sd
    loc = np.full(len(X), -1)
    loc[used] = np.arange(len(used))
    if pca and pca < Z.shape[1]:
        Ze = Z[loc[enroll]]
        ev, V = np.linalg.eigh(Ze.T @ Ze / len(Ze))
        o = np.argsort(ev)[::-1][:pca]
        Z = Z @ (V[:, o] / np.sqrt(ev[o] + 1e-9) if whiten else V[:, o])
    st = plda.fit(Z[loc[enroll]], keys[enroll], col[enroll], alpha)
    Y = plda.transform(Z, col[used], st)
    if tied:
        return plda.scores_tied(Y, col[used], [loc[np.asarray(g)] for g in cg], [loc[np.asarray(g)] for g in qg],
                                plda.fit_tied(Y[loc[enroll]], keys[enroll], col[enroll]))
    return plda.scores(Y, [loc[np.asarray(g)] for g in cg], [loc[np.asarray(g)] for g in qg], st['lam'])


def all_splits(X, idx, pca, alpha, whiten, draws=3, tied=False):
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    return {key: plda_component(X, keys, col, cg, qg, pca, alpha, whiten, tied) for key, (cg, qg) in splits(idx, draws).items()}


def solo_report(S):
    """S：{(池, 抽樣, k): 分數矩陣}。回傳 (全部, public, private, 每題 1／2／3／5 盤) 的 qscore 平均。"""
    q = {key: qscore(m).mean() for key, m in S.items()}
    pick = lambda f: float(np.mean([v for key, v in q.items() if f(key)]))
    return (pick(lambda key: True), pick(lambda key: key[0] == 'public'), pick(lambda key: key[0] == 'private'),
            [pick(lambda key, s=s: key[2] == s) for s in KS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default='runs/kgx_B_gamefeat_raw.npz')
    ap.add_argument('--mode', default='all', choices=['all', 'phase'])
    ap.add_argument('--pca', type=int, default=128)  # 0：不降維
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--no_whiten', action='store_true')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--name', default='kgB_plda')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tied', action='store_true')  # 黑白共享身分的 PLDA 計分
    args = ap.parse_args()
    t0 = time.time()
    idx = load_cache('data/cache/tests_1111')[0]
    with np.load(args.feat) as f:
        assert (f['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), '特徵檔和快取順序對不上'
    X = game_vectors(args.feat, args.mode)
    S = all_splits(X, idx, args.pca, args.alpha, not args.no_whiten, args.draws, args.tied)
    np.savez(args.out, **{f'{args.name}|1500|{p}|{d}|{k}': m.astype(np.float32) for (p, d, k), m in S.items()})
    a, pub, pri, ks = solo_report(S)
    red = f'主成分 {args.pca}{"" if args.no_whiten else "（白化）"}' if args.pca and args.pca < X.shape[1] else '不降維'
    print(f'{args.name}（{args.feat}，{args.mode}，{X.shape[1]} 維 → {red}，alpha {args.alpha:g}{"，黑白共享" if args.tied else ""}）'
          f'單獨 {a:.4f}（public {pub:.4f}、private {pri:.4f}；每題 1／2／3／5 盤 ' + '／'.join(f'{v:.4f}' for v in ks) +
          f'）；{len(S)} 個（池, 抽樣, k），耗時 {time.time() - t0:.0f} 秒；已存到 {args.out}', flush=True)


if __name__ == '__main__':
    main()
