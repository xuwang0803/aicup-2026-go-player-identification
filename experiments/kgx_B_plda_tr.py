"""軌道 B 的 PLDA 加上訓練集玩家當外部資料（kgx_B_trainfeat.py 的每盤平均選擇殘差，7,000 人 × 8 盤）。
本池候選只有 600 人，384 維的人與人之間共變異數估不準；這裡把兩個共變異數都換成
  (本池候選的估計 + w × 訓練集玩家的估計) / (1 + w)
其他步驟和 kgx_B_plda.py 的 plda_component（--mode all --pca 0）完全相同：每維標準化與依顏色扣平均只用本池資料盤，
訓練集玩家用同一組標準化、扣自己的顏色平均。w＝0 時和 kgx_B_plda.py 逐位元相同。題目盤（qg）不參與任何統計量。
一次跑多個 w，每個 w 存一個分數檔（鍵「名稱w標記|1500|池|抽樣|k」，w 的小數點寫成 p）。
--feat、--layer（和 --train）可以逗號分隔多個：每盤向量依序串接成一個長向量再做同一個 PLDA（例如三層 1152 維）。
用法: python -I -X utf8 experiments/kgx_B_plda_tr.py --feat runs/kgx_B_gamefeat_res_trunkfinal.npz --layer trunkfinal --alpha 0.3 --w 0,0.3,1,3 --name kgTPF --out_prefix runs/kgx_B_pldatr_res_trunkfinal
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
from kgx_B_plda import game_vectors, solo_report
from selftest_v6add import splits


def fit_mix(Xp, pidp, colp, Xt, pidt, colt, alpha, w):
    """plda.fit 的兩個共變異數改成本池與訓練集的加權平均。w＝0 時和 plda.fit 相同。"""
    mu = {c: Xp[colp == c].mean(0) for c in 'BW'}
    mut = {c: Xt[colt == c].mean(0) for c in 'BW'}
    Xpc = Xp - np.where((colp == 'B')[:, None], mu['B'][None, :], mu['W'][None, :])
    Xtc = Xt - np.where((colt == 'B')[:, None], mut['B'][None, :], mut['W'][None, :])
    mix = lambda a, b: (a + w * b) / (1 + w)
    W1 = plda.whitener(mix(plda.within(Xpc, pidp)[0], plda.within(Xtc, pidt)[0]), alpha)
    Zp = plda.unit(Xpc @ W1) * np.sqrt(Xp.shape[1])
    Zt = plda.unit(Xtc @ W1) * np.sqrt(Xp.shape[1])
    Swp, Sbp = plda.within(Zp, pidp)
    Swt, Sbt = plda.within(Zt, pidt)
    W2 = plda.whitener(mix(Swp, Swt), alpha)
    B = W2 @ mix(Sbp, Sbt) @ W2
    ev, V = np.linalg.eigh((B + B.T) / 2)
    return dict(mu_B=mu['B'], mu_W=mu['W'], W1=W1, T=W2 @ V, lam=np.maximum(ev, 1e-6))


def load_inputs(feat, train, layer, keys):
    """本池每盤向量（多個檔依序串接）與訓練集每盤向量、玩家、執色。自我測驗與正式版（kgx_B_prod_tr.py）共用。"""
    feats, layers = feat.split(','), layer.split(',')
    trains = train.split(',') * (len(feats) if ',' not in train else 1)
    assert len(feats) == len(layers) == len(trains)
    for fp in feats:
        with np.load(fp) as f:
            assert (f['key'].astype(str) == keys).all(), '特徵檔和快取順序對不上'
    X = np.concatenate([game_vectors(fp, 'all') for fp in feats], 1)
    parts, ref = [], None
    for tp, layer_ in zip(trains, layers):
        with np.load(tp) as f:
            li = list(f['layers'].astype(str)).index(layer_)
            parts.append(f['mean'][:, li, :].astype(np.float64))
            if ref is None:
                ref = f['row'].copy()
                pidt, colt = f['player'].astype(str), f['color'].astype(str)
            assert (f['row'] == ref).all(), '訓練集特徵檔的盤順序不同'
    return X, np.concatenate(parts, 1), pidt, colt


def component(X, keys, col, cg, qg, Xt, pidt, colt, alpha, ws):
    """一組（候選盤 cg、題目盤 qg）的分數矩陣，每個 w 一個（題數 × 候選數）。標準化與 PLDA 統計量只用 cg 與訓練集，qg 不參與。"""
    enroll = np.concatenate([np.asarray(g) for g in cg])
    used = np.unique(np.concatenate([enroll] + [np.asarray(g) for g in qg]))
    mu, sd = X[enroll].mean(0), X[enroll].std(0) + 1e-9
    Z = (X[used] - mu) / sd
    Zt = (Xt - mu) / sd
    loc = np.full(len(X), -1)
    loc[used] = np.arange(len(used))
    out = {}
    for w in ws:
        st = fit_mix(Z[loc[enroll]], keys[enroll], col[enroll], Zt, pidt, colt, alpha, w)
        Y = plda.transform(Z, col[used], st)
        out[w] = plda.scores(Y, [loc[np.asarray(g)] for g in cg], [loc[np.asarray(g)] for g in qg], st['lam'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)  # 逗號分隔多個時，每盤向量依序串接（--layer 要一一對應）
    ap.add_argument('--train', default='runs/kgx_B_trainfeat_r1d_res.npz')  # 一個，或和 --feat 一一對應
    ap.add_argument('--layer', required=True)  # trunk_after_block5／8／11／14、trunkfinal，逗號分隔
    ap.add_argument('--alpha', type=float, default=0.3)
    ap.add_argument('--w', default='0,0.3,1,3')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out_prefix', required=True)
    ap.add_argument('--draws', type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    idx = load_cache('data/cache/tests_1111')[0]
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    X, Xt, pidt, colt = load_inputs(args.feat, args.train, args.layer, keys)
    ws = [float(v) for v in args.w.split(',')]
    S = {w: {} for w in ws}
    for (p, d, k), (cg, qg) in splits(idx, args.draws).items():
        for w, m in component(X, keys, col, cg, qg, Xt, pidt, colt, args.alpha, ws).items():
            S[w][(p, d, k)] = m
    for w in ws:
        tag = f'{w:g}'.replace('.', 'p')
        out = f'{args.out_prefix}_w{tag}.npz'
        np.savez(out, **{f'{args.name}w{tag}|1500|{p}|{d}|{k}': m.astype(np.float32) for (p, d, k), m in S[w].items()})
        a, pub, pri, ks = solo_report(S[w])
        print(f'{args.name}w{tag}（{args.feat}，{args.layer}，alpha {args.alpha:g}，訓練集權重 w {w:g}）單獨 {a:.4f}（public {pub:.4f}、private {pri:.4f}；'
              f'每題 1／2／3／5 盤 ' + '／'.join(f'{v:.4f}' for v in ks) + f'）；已存到 {out}', flush=True)
    print(f'耗時 {time.time() - t0:.0f} 秒', flush=True)


if __name__ == '__main__':
    main()
