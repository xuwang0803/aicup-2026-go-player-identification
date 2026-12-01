"""KataGo 人類落子模型的段位特徵（experiments/katago_feats.py 的輸出）比對：experiments/selftest_kg.py「分段／單位化」的正式版。
每盤特徵＝每個段位設定在三個手數段（<40、40～99、≥100）的平均 log 機率（某段沒有手時用該設定的整盤平均），共 設定數×3 維。
比對：用本池候選盤的平均與標準差標準化，再用本池候選盤估 PLDA（src/plda.py，含每盤單位化）。呼叫端每池分開（官方 Q10）。
"""
import numpy as np

import plda


def load_kg(paths, n, hits=False):
    """把多個特徵檔接成 (快取盤數, 設定數×3) 的矩陣；沒算到的盤是 NaN。hits：再接每段「實際落子是最高機率」的比例。回傳 (矩陣, 段位設定)。"""
    fs = [np.load(p) for p in paths]
    profs = list(fs[0]['profiles'])
    assert all(list(f['profiles']) == profs for f in fs), '各檔的段位設定不同'
    rows, logp, cnt, top1 = (np.concatenate([f[k] for f in fs]) for k in ['rows', 'logp', 'cnt', 'top1'])
    allm = logp.sum(2) / np.maximum(cnt.sum(2), 1)
    mph = np.where(cnt > 0, logp / np.maximum(cnt, 1), allm[:, :, None]).reshape(len(rows), -1)
    if hits:
        t1 = np.where(cnt > 0, top1 / np.maximum(cnt, 1), (top1.sum(2) / np.maximum(cnt.sum(2), 1))[:, :, None])
        mph = np.concatenate([mph, t1.reshape(len(rows), -1)], 1)
    F = np.full((n, mph.shape[1]), np.nan)
    F[rows] = mph
    return F, profs


def kg_scores(F, keys, col, cg, qg, alpha=0.1):
    """F：load_kg 的矩陣；keys：每盤的玩家／題目編號；col：'B'／'W'。回傳 (題數, 候選數) 的 PLDA 對數機率。"""
    enroll = np.concatenate([np.asarray(g) for g in cg])
    used = np.concatenate([enroll] + [np.asarray(g) for g in qg])
    assert np.isfinite(F[used]).all(), '有候選或題目的盤沒有 KataGo 特徵'
    mu, sd = F[enroll].mean(0), F[enroll].std(0) + 1e-9
    Z = np.nan_to_num((F - mu) / sd)
    st = plda.fit(Z[enroll], keys[enroll], col[enroll], alpha)
    return plda.scores(plda.transform(Z, col, st), cg, qg, st['lam'])
