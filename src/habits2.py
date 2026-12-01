"""開局習慣第二版：把線索分組各自算 TF-IDF 相似度，再加權合併。
在模擬考的 400 位玩家上，重新隨機抽 3 次「100 盤候選 + 5～20 盤題目」，取平均分數，避免只對單一份抽樣過擬合。
用法: python -I src/habits2.py <cache_dir> <split_json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp

from cache import load_cache
from embed import score

GROUPS = ['open', 'open_seq', 'game_prefix', 'resp', 'pos', 'disp', 'meta']


def sinkhorn(S, tau=0.1, iters=100):
    """一對一校正：假設每位候選人恰好對應一題，交替把列與行正規化成機率。"""
    K = np.exp((S - S.max(1, keepdims=True)) / tau)
    for _ in range(iters):
        K /= K.sum(1, keepdims=True)
        K /= K.sum(0, keepdims=True)
    return K


def tokens_by_group(m_raw, is_black, hd):
    """m_raw: 該局每手的編碼（白棋 +361）。依實際顏色挑出目標玩家的手，不假設黑白交替。"""
    m = m_raw % 361
    n = len(m)
    t = 'B' if is_black else 'W'
    own = np.flatnonzero((m_raw >= 361) != bool(is_black))
    om = m[own]
    g = {k: [] for k in GROUPS}
    g['open'] = [f'{t}o{i}_{x}' for i, x in enumerate(om[:8])]
    g['open_seq'] = [f'{t}s{k}_' + '.'.join(map(str, om[:k])) for k in range(2, 9)] + \
                    [f'{t}b_{om[i]}_{om[i + 1]}' for i in range(min(12, len(om) - 1))]
    g['game_prefix'] = [f'{t}p{L}_' + '.'.join(map(str, m[:L])) for L in range(2, 13)]
    for k in own[:60]:
        if k > 0:
            g['resp'].append(f'{t}r_{m[k - 1]}_{m[k]}')
    g['pos'] = [f'{t}c_{x}' for x in om[8:60]]
    for k in own:
        if k > 0:
            p = m[k - 1]
            dr, dc = abs(m[k] // 19 - p // 19), abs(m[k] % 19 - p % 19)
            g['disp'].append(f'{t}d_{min(dr, 6)}_{min(dc, 6)}_{min(k // 50, 5)}')
    g['meta'] = [f'{t}hd{hd}', f'{t}len{n // 20}']  # hd 也加顏色前綴：執白題對執黑候選時才不會只靠 hd 詞配對
    return g


def game_matrices(idx, moves, rows, strip=False):
    """strip=True：詞拿掉顏色前綴（只在題目全是候選沒有的顏色時用，跨色時仍有部分習慣成立）。"""
    vocab = {k: {} for k in GROUPS}
    trip = {k: ([], []) for k in GROUPS}
    for gi, r in enumerate(rows):
        row = idx.iloc[r]
        off, n = int(row['offset']), int(row['n_moves'])
        m_raw = moves[off:off + n].astype(np.int64)
        for k, toks in tokens_by_group(m_raw, row['color'] == 'B', int(row['hd'])).items():
            for tok in (t[1:] for t in toks) if strip else toks:
                trip[k][0].append(gi)
                trip[k][1].append(vocab[k].setdefault(tok, len(vocab[k])))
    out = {}
    for k in GROUPS:
        X = sp.csr_matrix((np.ones(len(trip[k][0])), trip[k]), shape=(len(rows), len(vocab[k])))
        X.sum_duplicates()
        out[k] = X
    return out


def tfidf_rows(P):
    df = (P > 0).sum(0).A1
    idf = np.log((1 + P.shape[0]) / (1 + df)) + 1
    W = P.copy().astype(np.float64)
    W.data = np.log1p(W.data)
    W = W @ sp.diags(idf)
    norms = np.sqrt(W.multiply(W).sum(1)).A1
    return sp.diags(1 / np.maximum(norms, 1e-12)) @ W


def group_sims(mats, cand_groups, query_groups, indep=False):
    """mats: 每組的「每盤棋 × 詞彙」矩陣；回傳每組的 (題目 × 候選) 相似度，已做全域標準化。
    indep=True：IDF 與標準化的平均、標準差都只用候選估（候選之間的相似度），每題的分數不受同池其他題目影響。"""
    groups = cand_groups + query_groups
    rows = np.concatenate([np.full(len(g), i) for i, g in enumerate(groups)])
    cols = np.concatenate(groups)
    A = sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(groups), next(iter(mats.values())).shape[0]))
    nC = len(cand_groups)
    sims = {}
    for k, X in mats.items():
        if not indep:
            W = tfidf_rows(A @ X)
            S = (W[nC:] @ W[:nC].T).toarray()
            sims[k] = (S - S.mean()) / (S.std() + 1e-12)
            continue
        P = A @ X
        df = (P[:nC] > 0).sum(0).A1
        W = P.copy().astype(np.float64)
        W.data = np.log1p(W.data)
        W = W @ sp.diags(np.log((1 + nC) / (1 + df)) + 1)
        W = sp.diags(1 / np.maximum(np.sqrt(W.multiply(W).sum(1)).A1, 1e-12)) @ W
        C = (W[:nC] @ W[:nC].T).toarray()
        off = C[~np.eye(nC, dtype=bool)]
        S = (W[nC:] @ W[:nC].T).toarray()
        sims[k] = (S - off.mean()) / (off.std() + 1e-12)
    return sims


def draws(idx, split, n_draws, seed=0):
    rng = np.random.default_rng(seed)
    players = list(split['candidates'].keys())
    good = idx[(idx.ok == 1) & (idx.n_moves >= 9)]
    by_player = {p: good.index[good.player_id == p].values for p in players}
    out = [([split['candidates'][p] for p in players], [q['rows'] for q in split['queries']],
            np.array([players.index(q['player_id']) for q in split['queries']]))]
    for _ in range(n_draws - 1):
        cg, qg = [], []
        for p in players:
            r = by_player[p].copy()
            rng.shuffle(r)
            q = int(rng.integers(5, 21))
            cg.append(r[:100].tolist())
            qg.append(r[100:100 + q].tolist())
        out.append((cg, qg, np.arange(len(players))))
    return out, by_player


def main(cache_dir, split_json):
    idx, _, moves = load_cache(cache_dir)
    with open(split_json, encoding='utf-8') as f:
        split = json.load(f)
    ds, by_player = draws(idx, split, 3)
    all_rows = np.unique(np.concatenate(list(by_player.values())))
    local = {r: i for i, r in enumerate(all_rows)}
    mats = game_matrices(idx, moves, all_rows)
    sims = []
    for cg, qg, truth in ds:
        sims.append((group_sims(mats, [[local[r] for r in g] for g in cg], [[local[r] for r in g] for g in qg]), truth))

    def evaluate(w, sk=None):
        res = []
        for S_g, truth in sims:
            S = sum(w[k] * S_g[k] for k in GROUPS if w[k])
            if sk:
                S = sinkhorn(S, tau=sk)
            res.append(score(np.argsort(-S, axis=1), truth)[0])
        return float(np.mean(res)), res

    print('各組單獨使用（3 次抽樣平均）:')
    for k in GROUPS:
        w = {g: (1.0 if g == k else 0.0) for g in GROUPS}
        print(f'  {k:<12} {evaluate(w)[0]:.4f}', flush=True)

    w = {g: (1.0 if g == 'open' else 0.0) for g in GROUPS}
    best = evaluate(w)[0]
    grid = [0, 0.1, 0.25, 0.5, 1.0, 2.0]
    for rnd in range(2):
        for k in GROUPS:
            if k == 'open':
                continue
            for v in grid:
                w2 = dict(w, **{k: v})
                s = evaluate(w2)[0]
                if s > best + 1e-4:
                    best, w = s, w2
        print(f'第 {rnd + 1} 輪權重搜尋: {best:.4f}', {k: v for k, v in w.items() if v}, flush=True)
    s, per = evaluate(w)
    print(f'合併後: {s:.4f}（各次 {", ".join(f"{x:.4f}" for x in per)}）')
    for tau in [0.03, 0.1, 0.3, 1.0]:
        s_sk, per_sk = evaluate(w, sk=tau)
        print(f'合併 + 一對一校正 tau={tau}: {s_sk:.4f}（各次 {", ".join(f"{x:.4f}" for x in per_sk)}）')
    with open(os.path.join(os.path.dirname(split_json), 'habits2_weights.json'), 'w') as f:
        json.dump(w, f)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
