"""聯合推論共用：讀 ss_v26f.npz、細格點 T_k、D' 結構模擬題目、評分；和 experiments/excl/v24_add.py --fine --nset 8 同一套流程。
另含 Bethe（信念傳播）邊際機率版的分群互斥：每題恰一位、每群每位候選至多一題（G235、G13），
訊息用對數勝算、排除自己（cavity），最後依「每列正規化後的邊際機率」排序（對 qscore 是貝氏最佳的排序）。"""
import sys
import time

sys.path.insert(0, 'experiments/excl')
import numpy as np
from excl_lib import group_prices, rerank_groups

D = 'scratch/levers_night/joint/'
POOLS, DRAWS, KS = ['public', 'private'], [0, 1, 2], [1, 2, 3, 5]
UNITS = [(p, d) for p in POOLS for d in DRAWS]
GROUPS = [[2, 3, 5], [1, 3]]
T0 = time.time()
TGRID = np.exp(np.linspace(np.log(0.05), np.log(1.0), 301))


def load_ss(name='ss_v26f.npz'):
    z = np.load(D + name)
    return {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in POOLS for d in DRAWS for k in KS}


def fit_tk(SS):
    out = {}
    for k in KS:
        v = []
        for T in TGRID:
            s = []
            for p, d in UNITS:
                L = SS[p, d, k] / T
                m = L.max(1, keepdims=True)
                s.append((m[:, 0] + np.log(np.exp(L - m).sum(1)) - np.diag(L)).mean())
            v.append(np.mean(s))
        out[k] = float(TGRID[int(np.argmin(v))])
    return out


def gen(rng):
    perm = rng.permutation(600)
    k3, rest = perm[:100], perm[100:]
    k25 = rng.choice(rest, 200, replace=False)
    k1 = rng.choice(rest, 100, replace=False)
    return [(int(c), 3) for c in k3] + [(int(c), 2) for c in k25[:100]] + [(int(c), 5) for c in k25[100:]] + [(int(c), 1) for c in k1]


def gen_struct(rng, struct):
    """其他出題結構（excl_struct_d.py 的 D 與 A+20），檢查新方法是不是只在 D' 下才好。"""
    if struct == 'D':
        big = rng.choice(600, 300, replace=False)
        ks = rng.permutation([2] * 100 + [3] * 100 + [5] * 100)
        one = rng.choice(600, 100, replace=False)
        return [(int(c), 1) for c in one] + [(int(c), int(k)) for c, k in zip(big, ks)]
    m = int(struct[2:])  # 'A+20'
    cap = {k: 100 for k in KS}
    pool = rng.permutation(600)
    out = []
    for c in pool[:m]:
        k1, k2 = rng.choice([k for k in KS if cap[k] > 0], 2, replace=False)
        cap[k1] -= 1
        cap[k2] -= 1
        out += [(int(c), int(k1)), (int(c), int(k2))]
    rest = rng.permutation([k for k in KS for _ in range(cap[k])])
    return out + [(int(c), int(k)) for c, k in zip(pool[m:m + len(rest)], rest)]


def qsets(seed, nset=8, struct="D'"):
    if struct == "D'":
        return {(p, d): [gen(np.random.default_rng([POOLS.index(p), d, r, seed])) for r in range(nset)] for p, d in UNITS}
    return {(p, d): [gen_struct(np.random.default_rng([POOLS.index(p), d, r, seed, 7]), struct) for r in range(nset)] for p, d in UNITS}


def build_sets(SS, QS):
    """回傳 [(單位, M, kk, ans)]。"""
    out = []
    for u, sets in QS.items():
        for q in sets:
            M = np.stack([SS[u + (k,)][c] for c, k in q])
            out.append((u, M, np.array([k for _, k in q]), np.array([c for c, _ in q])))
    return out


def qsc(X, ans):
    t = X[np.arange(len(X)), ans]
    r = (X > t[:, None]).sum(1)
    return np.where(r < 5, np.exp(-r.astype(np.float64)), 0.0)


def baseline(M, kk, tk, ts=0.5, lams=(0.75, 0.75), n_iter=1000):
    return rerank_groups(M, kk, tk, ts, GROUPS, list(lams), n_iter)


def lse_excl(X, axis):
    """沿 axis 的「排除自己」log-sum-exp：out[i] = log Σ_{j≠i} exp(X[j])。
    非最大值的格子：總和裡還有最大值那一項（≥1），直接相減不會失真；最大值那格把自己設 0 後重加。只做一次 exp。"""
    j = np.expand_dims(X.argmax(axis), axis)
    m1 = np.take_along_axis(X, j, axis)
    E = np.exp(X - m1)
    tot = E.sum(axis, keepdims=True)
    out = np.log(np.maximum(tot - E, 1e-300))
    np.put_along_axis(E, j, 0.0, axis)
    np.put_along_axis(out, j, np.log(np.maximum(E.sum(axis, keepdims=True), 1e-300)), axis)
    return out + m1


def bp_groups(L, member, n_iter=300, damp=0.5, tol=1e-7):
    """Bethe 信念傳播。L：(題, 候選) 對數位能；member：(群, 題) 布林。
    回傳 (每群的欄→變數對數訊息 lb（群, 題, 候選；不在群的題為 0）, 實際迭代數, 最後一次最大變化)。"""
    G = member.shape[0]
    lb = np.zeros((G,) + L.shape)
    rows = [np.flatnonzero(member[g]) for g in range(G)]
    delta = np.inf
    for it in range(1, n_iter + 1):
        sb = lb.sum(0)
        la = L + sb                       # 變數 → 列
        lr = -lse_excl(la, 1)             # 列 → 變數
        new = np.zeros_like(lb)
        for g in range(G):
            r = rows[g]
            lg = L[r] + lr[r] + (sb[r] - lb[g][r])          # 變數 → 第 g 群的欄
            ex = lse_excl(lg, 0)
            new[g][r] = -np.logaddexp(0.0, ex)               # 第 g 群的欄 → 變數
        upd = damp * new + (1 - damp) * lb
        delta = float(np.abs(upd - lb).max())
        lb = upd
        if delta < tol:
            break
    return lb, it, delta


def bp_rerank(M, kk, tk, ts=1.0, lam=1.0, n_iter=300, damp=0.5, ret_info=False):
    T = np.array([tk[int(x)] for x in kk], dtype=np.float64) * ts
    L = M / T[:, None]
    member = np.array([np.isin(kk, g) for g in GROUPS])
    lb, it, delta = bp_groups(L, member, n_iter, damp)
    X = L + lam * lb.sum(0)
    return (X, it, delta) if ret_info else X


def evaluate(sets, fn):
    """fn(M, kk) → 排序分數。回傳 (每單位平均 dict, 每題 qscore, 每題 k, 每題單位編號)。"""
    pu, allq, allk, allu = {}, [], [], []
    for i, (u, M, kk, ans) in enumerate(sets):
        s = qsc(fn(M, kk), ans)
        pu.setdefault(u, []).append(s.mean())
        allq.append(s)
        allk.append(kk)
        allu.append(np.full(len(s), UNITS.index(u)))
    return {u: float(np.mean(v)) for u, v in pu.items()}, np.concatenate(allq), np.concatenate(allk), np.concatenate(allu)


def compare(name, res, base):
    pu, q, kk, uu = res
    bpu, bq, _, _ = base
    du = np.array([pu[u] - bpu[u] for u in UNITS])
    x = q - bq
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std() > 0 else 0.0
    per_k = '／'.join(f'{(q[kk == k] - bq[kk == k]).mean():+.4f}' for k in KS)
    return (f'{name}：擬真 {q.mean():.4f} 差 {du.mean():+.4f}（{int((du > 0).sum())}／6，public {du[:3].mean():+.4f}、private {du[3:].mean():+.4f}，'
            f'題單位 t {t:.2f}；k=1／2／3／5 {per_k}）'), du, t
