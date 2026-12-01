"""第九輪：把每盤的情境指紋（各設定對參考設定的平均 log 機率差，可分手數段）做成擬真成員檔，給第八輪的 synth_eval_choice.py 疊在 N24 上比。
計分是兩共變異數高斯模型（同 src/plda.py 的 scores，但不做單位化，因為維度很少、長度本身有資訊）：
  依執色扣平均 → 組內共變異數 Sw 白化 → 組間 Sb 對角化 → plda.scores。
統計量只用該（池, 抽樣, k）的登錄盤估，題目盤只拿來打分；兩池分開。切法同 experiments/selftest_v6add.py 的 splits(idx, 3)。
輸入：meta_fp_extract.py 的特徵檔（每盤一列，rows＝快取列號）。
用法: python -I -X utf8 experiments/round9/meta_fp_member.py --feat 特徵.npz --out 成員.npz --name mfp [--cols 全部|新]
"""
import argparse
import sys

sys.path.insert(0, 'experiments')
sys.path.insert(0, 'src')
import numpy as np

import plda  # noqa: E402
from kg_trunk import load_cache  # noqa: E402
from selftest_v6add import splits  # noqa: E402


def fit_stats(X, pid, col, alpha, std=False):
    mu = {c: X[col == c].mean(0) for c in 'BW'}
    Xc = X - np.stack([mu[c] for c in col])
    if std:  # 用登錄盤的每欄標準差先把各欄拉到同尺度，免得 alpha×trace 的嶺項把小尺度的欄壓掉（Codex 第三輪）
        s = Xc.std(0)
        Xc = Xc / s
    Sw, _ = plda.within(Xc, pid)
    W1 = plda.whitener(Sw, alpha)
    Sw2, Sb = plda.within(Xc @ W1, pid)
    B = (Sb + Sb.T) / 2
    ev, V = np.linalg.eigh(B)
    T = W1 @ V
    if std:
        T = np.diag(1.0 / s) @ T
    return dict(mu_B=mu['B'], mu_W=mu['W'], T=T, lam=np.maximum(ev, 1e-6))


def transform(X, col, st):
    Xc = X - np.where((col == 'B')[:, None], st['mu_B'][None, :], st['mu_W'][None, :])
    return Xc @ st['T']


def qscore_diag(S):
    t = np.diag(S)
    r = (S > t[:, None]).sum(1)
    return np.where(r < 5, np.exp(-r.astype(np.float64)), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='mfp')
    ap.add_argument('--cols', default='')  # 逗號分隔的欄號；空白＝全部
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--std', type=int, default=0)  # 1＝先用登錄盤每欄標準差標準化
    args = ap.parse_args()
    f = np.load(args.feat, allow_pickle=True)
    F, frows = f['F'].astype(np.float64), f['rows']
    if args.cols:
        F = F[:, [int(c) for c in args.cols.split(',')]]
    loc = {int(r): i for i, r in enumerate(frows)}
    idx = load_cache('data/cache/tests_1111')[0]
    col_all, key_all = idx.color.to_numpy(dtype=str), idx.key.to_numpy(dtype=str)
    out, solo = {}, {}
    for (p, d, k), (cg, qg) in splits(idx, 3).items():
        for i in range(len(cg)):
            assert not set(cg[i]) & set(qg[i]), '登錄盤和題目盤重疊'
        er = np.concatenate(cg)
        X = F[[loc[int(r)] for r in er]]
        st = fit_stats(X, key_all[er], col_all[er], args.alpha, bool(args.std))
        allr = np.unique(np.concatenate([er] + list(qg)))
        Y = transform(F[[loc[int(r)] for r in allr]], col_all[allr], st)
        pos = {int(r): i for i, r in enumerate(allr)}
        S = plda.scores(Y, [[pos[int(r)] for r in g] for g in cg], [[pos[int(r)] for r in g] for g in qg], st['lam'])
        assert S.shape == (600, 600) and np.isfinite(S).all()
        out[f'{args.name}|1500|{p}|{d}|{k}'] = S.astype(np.float32)
        solo[p, d, k] = qscore_diag(S).mean()
    np.savez(args.out, **out)
    for k in [1, 2, 3, 5]:
        print(f'k={k} 單獨 ' + '、'.join(f'{p}/{d} {v:.4f}' for (p, d, kk), v in sorted(solo.items()) if kk == k))
    print(f'單獨平均 {np.mean(list(solo.values())):.4f}（亂猜約 0.0026）；存檔 {args.out}')


if __name__ == '__main__':
    main()
