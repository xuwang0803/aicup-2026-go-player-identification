"""通用的提交檔獨立核對（不呼叫 variant_real.py、excl_lib.py）：用另一種寫法（逐列因子、每群欄因子的交替正規化）
從 runs/comp_real_v21.npz 與 runs/head/ 原始分數檔重組總分與分群互斥，新題前五名要和 --sub 完全相同；原題 800 列要和 --ref 相同；格式檢查。
--groups 的寫法和 variant_real.py 相同（「γ:頭,頭;γ:頭,…」），--tk 是每題 1／2／3／5 盤的溫度。另印新題第一名和 --ref 不同的題數（依盤數）。
用法: python -I -X utf8 experiments/excl/verify_fusion.py --groups "…" --tk 0.281,0.200,0.176,0.176 --sub submissions/sub_X.csv --ref submissions/sub_Y.csv
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

R = 'runs/'
ap = argparse.ArgumentParser()
ap.add_argument('--groups', required=True)
ap.add_argument('--tk', required=True)
ap.add_argument('--sub', required=True)
ap.add_argument('--ref', required=True)
ap.add_argument('--o', type=float, default=8.0)
ap.add_argument('--z', type=float, default=0.625)
ap.add_argument('--bp', default='', help='重排改用 Bethe 信念傳播「溫度倍數,λ,次數」（阻尼 0.5、容許 1e-3；下面的 indep_bp 是獨立寫法）；空白＝交替正規化')
args = ap.parse_args()
GROUPS = [(float(g.split(':')[0]), g.split(':')[1].split(',')) for g in args.groups.split(';')]
TK = dict(zip([1, 2, 3, 5], map(float, args.tk.split(','))))
comp = np.load(R + 'comp_real_v21.npz', allow_pickle=False)


def z(M):
    M = np.asarray(M, dtype=np.float64)
    return (M - M.mean(1)[:, None]) / (M.std(1)[:, None] + 1e-12)


def indep_bp(L, member, n_iter, damp=0.5, tol=1e-3):
    """BP 的獨立寫法（研究審查的 rv_bp.py）：逐列、逐欄排序後算排除自己的 log-sum-exp，不共用 excl_lib.lse_excl。回傳 (群, 題, 候選) 的欄訊息。"""
    G = member.shape[0]
    n, m = L.shape
    col = np.zeros((G, n, m))
    for it in range(n_iter):
        tot = col.sum(0)
        a = L + tot
        row = np.empty_like(a)
        for q in range(n):
            x = a[q]
            o = np.argsort(-x)
            m1, m2 = x[o[0]], x[o[1]]
            s_all = np.exp(x - m1).sum()
            ex = np.log(np.maximum(s_all - np.exp(x - m1), 1e-300)) + m1
            ex[o[0]] = np.log(np.exp(x[o[1:]] - m2).sum()) + m2
            row[q] = -ex
        new = np.zeros_like(col)
        for g in range(G):
            idx = np.flatnonzero(member[g])
            b = L[idx] + row[idx] + tot[idx] - col[g][idx]
            for c in range(m):
                x = b[:, c]
                o = np.argsort(-x)
                m1 = x[o[0]]
                s_all = np.exp(x - m1).sum()
                ex = np.log(np.maximum(s_all - np.exp(x - m1), 1e-300)) + m1
                if len(x) > 1:
                    m2 = x[o[1]]
                    ex[o[0]] = np.log(np.exp(x[o[1:]] - m2).sum()) + m2
                new[g][idx, c] = -np.logaddexp(0.0, ex)
        upd = damp * new + (1 - damp) * col
        delta = np.abs(upd - col).max()
        col = upd
        if delta < tol:
            break
    return col


sub = pd.read_csv(args.sub)
ref = pd.read_csv(args.ref)
assert len(sub) == 1600 and sub.question_id.is_unique and list(sub.columns) == list(ref.columns)
assert (sub.iloc[:, 1:].nunique(axis=1) == 5).all(), '有題目前五名重複'
old = sub.question_id.str.match(r'^(pub|priv)_q_')
assert sub[old].reset_index(drop=True).equals(ref[ref.question_id.str.match(r'^(pub|priv)_q_')].reset_index(drop=True))
print(f'原題 {int(old.sum())} 列和 {args.ref} 相同', flush=True)
ok = True
for pool, pre in [('public', 'pub2'), ('private', 'priv2')]:
    qk, ck = comp[f'questions_{pool}'], comp[f'cands_{pool}']
    tot = comp[f'B|{pool}'].astype(np.float64).copy()
    for gm, names in GROUPS:
        acc = 0
        for n in names:
            h = np.load(R + f'head/{n}.npz')
            assert (h[f'q_{pool}'] == qk).all() and (h[f'c_{pool}'] == ck).all(), f'{n} 的題目或候選順序不同'
            acc = acc + z(h[f'S_{pool}'])
        tot += gm * z(acc / len(names))
    tot = z(tot + args.o * comp[f'O|{pool}']) + args.z * comp[f'Z|{pool}']
    k = comp[f'k|{pool}']
    L = tot / (np.array([TK[int(x)] for x in k]) * 0.5)[:, None]
    K = np.exp(L - L.max(1)[:, None])
    mem = [np.isin(k, [2, 3, 5]), np.isin(k, [1, 3])]
    V = np.ones((2, L.shape[1]))
    for _ in range(1000):
        for g in range(2):
            rowf = np.ones_like(K)
            for g2 in range(2):
                rowf = np.where(mem[g2][:, None], rowf * V[g2][None, :], rowf)
            a = 1.0 / (K * rowf).sum(1)
            contrib = (K * rowf * a[:, None])[mem[g]].sum(0) / V[g]
            V[g] = np.minimum(1.0, 1.0 / contrib)
    F = L - 0.75 * sum(np.where(mem[g][:, None], -np.log(V[g])[None, :], 0.0) for g in range(2))
    if args.bp:  # 改用 BP 時覆蓋上面交替正規化的結果
        ts, lam, n_iter = args.bp.split(',')
        L = tot / (np.array([TK[int(x)] for x in k]) * float(ts))[:, None]
        col = indep_bp(L, np.array(mem), int(n_iter))
        F = L + float(lam) * col[0] + float(lam) * col[1]
    top = np.argsort(-F, axis=1, kind='stable')[:, :5]
    mine = pd.DataFrame([[qk[i]] + [ck[j] for j in top[i]] for i in range(len(qk))], columns=sub.columns)
    theirs = sub[sub.question_id.str.startswith(pre + '_q_')].reset_index(drop=True)
    same = mine.equals(theirs)
    ok &= same
    tr = ref[ref.question_id.str.startswith(pre + '_q_')].reset_index(drop=True)
    diff = (theirs.top_1 != tr.top_1).to_numpy()
    chk = Counter(int(x) for x in k[diff])
    print(f'{pool}：獨立重算的新題前五名和提交檔完全相同 {same}；第一名和 {args.ref} 不同 {int(diff.sum())} 題（每題 1／2／3／5 盤 '
          + '／'.join(str(chk.get(x, 0)) for x in [1, 2, 3, 5]) + '）', flush=True)
assert ok
print('全部核對通過')
