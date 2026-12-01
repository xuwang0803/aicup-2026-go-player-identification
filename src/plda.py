"""PLDA 比對（考慮題目盤數與候選盤數）。流程：依顏色扣平均 → Sw 白化 → 每盤單位化 → 再白化 → 把 Sb 對角化。
每位玩家的向量 ~ N(0, diag(lam))，每盤 = 玩家向量 + N(0, I)。候選有 n 盤、題目有 k 盤時，
候選的後驗平均 = 候選平均 × lam/(lam+1/n)，題目平均的預測變異 = 1/k + lam − lam²/(lam+1/n)；分數是預測的對數機率。
統計量一律用沒參與訓練的保留玩家估計（fit），套用到測試集時不用測試資料。
"""
import numpy as np


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def within(X, pid):
    """同一玩家內的共變異數 Sw，以及玩家平均的共變異數 Sb（已扣掉平均帶來的 Sw/n 偏差）。"""
    codes, inv = np.unique(pid, return_inverse=True)
    n = np.bincount(inv)
    S = np.zeros((len(codes), X.shape[1]))
    np.add.at(S, inv, X)
    M = S / n[:, None]
    R = X - M[inv]
    Sw = R.T @ R / (len(X) - len(codes))
    Mc = M - M.mean(0)
    Sb = Mc.T @ Mc / (len(codes) - 1) - Sw * np.mean(1.0 / n)
    return Sw, Sb


def whitener(Sw, alpha):
    ev, V = np.linalg.eigh(Sw + alpha * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
    return V @ np.diag(ev ** -0.5) @ V.T


def fit(X, pid, col, alpha=0.1):
    """X: 保留玩家每盤向量；pid：玩家；col：'B'／'W'。回傳可以存檔的統計量。"""
    mu = {c: X[col == c].mean(0) for c in 'BW'}
    Xc = X - np.stack([mu[c] for c in col])
    W1 = whitener(within(Xc, pid)[0], alpha)
    Zu = unit(Xc @ W1) * np.sqrt(X.shape[1])
    Sw, Sb = within(Zu, pid)
    W2 = whitener(Sw, alpha)
    B = W2 @ Sb @ W2
    ev, V = np.linalg.eigh((B + B.T) / 2)
    return dict(mu_B=mu['B'], mu_W=mu['W'], W1=W1, T=W2 @ V, lam=np.maximum(ev, 1e-6))


def transform(X, col, st):
    Xc = X - np.where((col == 'B')[:, None], st['mu_B'][None, :], st['mu_W'][None, :])
    return (unit(Xc @ st['W1']) * np.sqrt(X.shape[1])) @ st['T']


def fit_tied(Y, pid, col):
    """黑白共享身分（tied）：transform 後每一維，玩家有黑、白兩個身分值 (yB, yW) ~ N(0, [[a, c], [c, b]])，每盤 = 該色身分 + N(0, s2)。
    s2 用同一玩家同一顏色內的變異；a、b、c 用玩家各色平均的二次動差扣掉 s2/n 估計。只用資料盤（呼叫端傳入）。"""
    st = {'mu_B': Y[col == 'B'].mean(0), 'mu_W': Y[col == 'W'].mean(0)}
    Yc = Y - np.where((col == 'B')[:, None], st['mu_B'][None, :], st['mu_W'][None, :])
    grp = np.char.add(pid.astype(str), col.astype(str))
    codes, inv = np.unique(grp, return_inverse=True)
    n = np.bincount(inv).astype(float)
    S = np.zeros((len(codes), Y.shape[1]))
    np.add.at(S, inv, Yc)
    M = S / n[:, None]
    s2 = ((Yc - M[inv]) ** 2).sum(0) / (len(Yc) - len(codes))
    gp = np.array([c[:-1] for c in codes])
    gc = np.array([c[-1] for c in codes])
    mom = {}
    for c in 'BW':
        m = gc == c
        mom[c] = np.mean(M[m] ** 2 - s2[None, :] / n[m, None], 0)
    pB = dict(zip(gp[gc == 'B'], np.flatnonzero(gc == 'B')))
    both = [(pB[p], i) for i, p in zip(np.flatnonzero(gc == 'W'), gp[gc == 'W']) if p in pB]
    iB, iW = np.array(both).T
    st.update(s2=s2, a=np.maximum(mom['B'], 1e-6), b=np.maximum(mom['W'], 1e-6), c=(M[iB] * M[iW]).mean(0))
    lim = 0.99 * np.sqrt(st['a'] * st['b'])
    st['c'] = np.clip(st['c'], -lim, lim)
    return st


def scores_tied(Y, col, cg, qg, st):
    """fit_tied 的模型下，題目各色平均在候選後驗下的預測對數機率（每維獨立，2×2 閉式解）。回傳 (題數, 候選數)。"""
    Yc = Y - np.where((col == 'B')[:, None], st['mu_B'][None, :], st['mu_W'][None, :])
    isb = col == 'B'
    a, b, c, s2 = st['a'], st['b'], st['c'], st['s2']

    def stats(groups):
        nB = np.array([isb[g].sum() for g in groups], float)[:, None]
        nW = np.array([len(g) for g in groups], float)[:, None] - nB
        mB = np.stack([Yc[np.asarray(g)[isb[g]]].sum(0) for g in groups]) / np.maximum(nB, 1)
        mW = np.stack([Yc[np.asarray(g)[~isb[g]]].sum(0) for g in groups]) / np.maximum(nW, 1)
        return nB, nW, mB, mW

    nB, nW, mB, mW = stats(cg)
    det = a * b - c * c
    # 後驗精度 = 先驗精度 + diag(nB, nW)/s2；先驗精度 = [[b, -c], [-c, a]]/det
    pBB, pWW, pBW = b / det + nB / s2, a / det + nW / s2, -c / det
    dP = pBB * pWW - pBW * pBW
    vBB, vWW, vBW = pWW / dP, pBB / dP, -pBW / dP  # 後驗共變異
    hB, hW = nB * mB / s2, nW * mW / s2
    muB, muW = vBB * hB + vBW * hW, vBW * hB + vWW * hW
    kB, kW, qB, qW = stats(qg)
    out = np.empty((len(qg), len(cg)))
    for i in range(len(qg)):
        if kW[i, 0] == 0:
            var = vBB + s2 / kB[i, 0]
            out[i] = -0.5 * (((qB[i][None, :] - muB) ** 2) / var + np.log(var)).sum(1)
        elif kB[i, 0] == 0:
            var = vWW + s2 / kW[i, 0]
            out[i] = -0.5 * (((qW[i][None, :] - muW) ** 2) / var + np.log(var)).sum(1)
        else:
            cBB, cWW, cBW = vBB + s2 / kB[i, 0], vWW + s2 / kW[i, 0], vBW
            dC = cBB * cWW - cBW * cBW
            eB, eW = qB[i][None, :] - muB, qW[i][None, :] - muW
            out[i] = -0.5 * ((cWW * eB * eB - 2 * cBW * eB * eW + cBB * eW * eW) / dC + np.log(dC)).sum(1)
    return out


def scores(Y, cg, qg, lam):
    """Y：transform 後的每盤向量；cg／qg：每位候選、每題的盤號清單。回傳 (題數, 候選數) 的對數機率。"""
    C = np.stack([Y[g].mean(0) for g in cg])
    Q = np.stack([Y[g].mean(0) for g in qg])
    n = np.array([len(g) for g in cg], float)[:, None]
    shrink = lam[None, :] / (lam[None, :] + 1.0 / n)
    Mu, Vp = C * shrink, lam[None, :] * (1 - shrink)
    out = np.empty((len(qg), len(cg)))
    for i, g in enumerate(qg):
        var = Vp + 1.0 / len(g)
        out[i] = -0.5 * (((Q[i][None, :] - Mu) ** 2) / var + np.log(var)).sum(1)
    return out
