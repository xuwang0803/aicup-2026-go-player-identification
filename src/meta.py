"""讓先（HD=1）比例的對數機率：每位候選下讓先棋局的比例因人而異（同池候選的變異約是二項分佈的 2.8 倍），
用 Beta 先驗估計每位候選的比例，再算題目各盤 HD 的序列預測對數機率。先驗只用同一池的候選估計（官方 Q10 兩池不得混用）。
"""
import numpy as np


def beta_ll(xc, nc, xq_seq, p0, tau):
    """二元特徵的 Beta 先驗序列預測對數機率。xc／nc：每位候選的 1 次數／總盤數 (C,)；xq_seq：題目各盤的 0／1。"""
    ll = np.zeros(len(xc))
    s1 = s0 = 0
    for x in xq_seq:
        a1, a0 = xc + tau * p0 + s1, (nc - xc) + tau * (1 - p0) + s0
        ll += np.log((a1 if x else a0) / (a1 + a0))
        s1, s0 = s1 + x, s0 + (1 - x)
    return ll


def hd_prior(groups, hd):
    """groups：同一池每位候選的盤號清單；hd：每盤 0／1。回傳 (HD=1 比例, Beta 集中度)，集中度用動差法估計。"""
    x = np.array([hd[g].sum() for g in groups], float)
    n = np.array([len(g) for g in groups], float)
    p = x.sum() / n.sum()
    ratio = np.var(x) / (np.mean(n) * p * (1 - p))
    rho = max((ratio - 1) / (np.mean(n) - 1), 1e-3)
    return p, 1 / rho - 1


def hd_loglik(cg, qg, hd, p0, tau):
    """回傳 (題數, 候選數) 的對數機率。"""
    xc = np.array([hd[g].sum() for g in cg], float)
    nc = np.array([len(g) for g in cg], float)
    return np.stack([beta_ll(xc, nc, hd[g], p0, tau) for g in qg])
