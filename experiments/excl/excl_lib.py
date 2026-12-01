"""跨題互斥重排（正式流程用）：同一池的新題「每位候選最多是一題的答案」的軟性版本。
L＝S／(T_k×ts)（T_k 依該題盤數），對 softmax(L) 做「每列和 1、每欄和 ≤1」的交替正規化（乘法形式 Sinkhorn），
固定跑 N 次後取欄的對偶價格 u（≥0）。排序分數＝L − λ·u。
這個交替正規化收斂很慢（誤差約和迭代次數成反比），完全收斂時被兩題搶的候選價格會很高；
所以 N 是方法的一部分（提前停止＝限制價格），在自我測驗裡和 ts、λ 一起選，正式流程用一樣的 N。
只用同一池的題目分數，不讀答案、不跨池。
"""
import numpy as np


def col_prices(L, iters, cap=np.inf):
    """從 v＝1 開始交替正規化，回傳 {迭代次數: u}，iters 是要記下的迭代次數集合。
    cap：價格上限（候選當第二題答案的代價；對偶 u ∈ [0, cap]），預設不設限。"""
    K = np.exp(L - L.max(1, keepdims=True))
    v = np.ones(L.shape[1])  # v = exp(-u)
    vmin = np.exp(-cap)
    out = {}
    for it in range(1, max(iters) + 1):
        v = np.clip(1.0 / (K.T @ (1.0 / (K @ v))), vmin, 1.0)
        if it in iters:
            out[it] = -np.log(v)
    return out


def rerank(S, k, tk, ts, lam, n_iter, cap=np.inf):
    """S：(題, 候選) 最終分數；k：每題盤數；tk：{盤數: 溫度}；ts：溫度倍數；lam：價格倍數；n_iter：交替正規化次數；cap：價格上限。"""
    T = np.array([tk[int(x)] for x in k], dtype=np.float64) * ts
    L = S / T[:, None]
    return L - lam * col_prices(L, {n_iter}, cap)[n_iter][None, :]


def group_prices(L, member, n_iter):
    """分群版：member 是 (群數, 題數) 的 0／1，每群內每位候選最多一題（欄和 ≤1），每列和 1，同時滿足所有群。
    交替正規化：依序更新每群的欄因子 v_g（列的因子＝它所屬各群 v 的乘積）。只有一群時和 col_prices 相同。回傳 (群數, 候選數) 的價格。"""
    K = np.exp(L - L.max(1, keepdims=True))
    member = np.asarray(member, dtype=bool)
    pats, pid = np.unique(member.T, axis=0, return_inverse=True)
    pid = np.asarray(pid).ravel()
    Ks = [K[pid == p] for p in range(len(pats))]
    V = np.ones((member.shape[0], L.shape[1]))
    for _ in range(n_iter):
        for g in range(len(V)):
            col = np.zeros(L.shape[1])
            for pat, Kp in zip(pats, Ks):
                if not pat[g]:
                    continue
                F = np.prod(V[pat], axis=0)
                col += (Kp.T @ (1.0 / (Kp @ F))) * (F / V[g])
            V[g] = np.minimum(1.0, 1.0 / col)
    return -np.log(V)


def rerank_groups(S, k, tk, ts, groups, lams, n_iter):
    """groups：每群包含的盤數，例如 [[2, 3, 5], [1, 3]]；lams：各群的價格倍數。其他同 rerank。"""
    T = np.array([tk[int(x)] for x in k], dtype=np.float64) * ts
    L = S / T[:, None]
    member = np.array([np.isin(k, g) for g in groups])
    U = group_prices(L, member, n_iter)
    return L - sum(lam * member[g][:, None] * U[g][None, :] for g, lam in enumerate(lams))


def lse_excl(X, axis):
    """沿 axis 的「排除自己」log-sum-exp：out[i] = log Σ_{j≠i} exp(X[j])。最大值那格把自己設 0 後重加。寫法同研究的 jlib.lse_excl。"""
    j = np.expand_dims(X.argmax(axis), axis)
    m1 = np.take_along_axis(X, j, axis)
    E = np.exp(X - m1)
    tot = E.sum(axis, keepdims=True)
    out = np.log(np.maximum(tot - E, 1e-300))
    np.put_along_axis(E, j, 0.0, axis)
    np.put_along_axis(out, j, np.log(np.maximum(E.sum(axis, keepdims=True), 1e-300)), axis)
    return out + m1


def rerank_bp(S, k, tk, ts, groups, lams, n_iter, damp=0.5, tol=1e-3):
    """分群互斥的 Bethe 信念傳播版（研究結論_1117_凌晨 的 P1：ts 0.7、λ 0.5／0.5、60 次）。
    L＝S／(T_k×ts)；每題恰一位候選、每群每位候選至多一題。訊息用對數勝算，阻尼 damp，最大變化 < tol 就停。
    排序分數＝L＋Σ_g λ_g·（第 g 群欄因子給這一格的訊息；不在該群的題為 0）。寫法同研究的 jlib.bp_groups。"""
    T = np.array([tk[int(x)] for x in k], dtype=np.float64) * ts
    L = S / T[:, None]
    rows = [np.flatnonzero(np.isin(k, g)) for g in groups]
    lb = np.zeros((len(groups),) + L.shape)
    for _ in range(n_iter):
        sb = lb.sum(0)
        lr = -lse_excl(L + sb, 1)
        new = np.zeros_like(lb)
        for g, r in enumerate(rows):
            new[g][r] = -np.logaddexp(0.0, lse_excl(L[r] + lr[r] + (sb[r] - lb[g][r]), 0))
        upd = damp * new + (1 - damp) * lb
        delta = float(np.abs(upd - lb).max())
        lb = upd
        if delta < tol:
            break
    X = L
    for g, lam in enumerate(lams):
        X = X + lam * lb[g]
    return X
