"""候選池自我測驗的加強實驗：以第三版設定為基準，在同一批題目上成對比較三種改法。
A 基準：第三版（8 個模型、PLDA 統計量 other+self、開局無色、a＝2＋2×盤數、每題標準化、不校正）
B 盤局資訊：讓子（HD）與「各讓子程度下的執黑比例」的 Beta 先驗對數機率、log 手數的高斯對數機率，權重 b
C 分段串接：每個模型的每盤向量改成數段手數範圍的平均串接起來，再做 PLDA（開局專練模型維持 7～40 手）
D 候選端標準化：另一池候選每人隨機取 k 盤當假題（一定不是本池的人），扣掉每位候選被假題打到的平均分數
只用兩池候選庫，不碰題目池（官方 Q10 允許候選池用於校正、正規化）。抽樣方式和 experiments/selftest.py 相同。
用法: python -I experiments/selftest_x.py [--draws 3] [--dump runs/dump_selftest_x.npz]
"""
import argparse
import json
import sys

sys.path.insert(0, 'src')
import numpy as np
import pandas as pd

import plda
from cache import load_cache
from embed import TOP_W, range_means
from habits2 import GROUPS, game_matrices, group_sims

R = 'runs'
MODELS = {'P': 'v2_pc36k', 'sg': 'v2_sg36k', 'sg12': 'v2_sg_s12', 'sg11': 'v2_sg_s11', 'sg13': 'v2_sg_s13',
          'sg14': 'v2_sg_s14', 'M32': 'v2_sgM32_s20', 'sgE17': 'v2_sgE17_s22'}
K_TO = {'sgE17': 40}
KS = [1, 2, 3, 5]
POOLS = ['public', 'private']
VARIANTS = {'整盤': [(7, None)], '兩段': [(7, 40), (40, None)], '三段': [(7, 40), (40, 100), (100, None)]}


def rz(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def qscore(S):
    t = S[np.arange(len(S)), np.arange(len(S))]
    r = (S > t[:, None]).sum(1)
    return np.where(r < 5, TOP_W[np.minimum(r, 4)], 0.0)


def vectors(d, n, phases):
    if n in K_TO:  # 開局專練模型只練到第 40 手，各版本都用 7～40 手
        return range_means(d['sums'], d['counts'], d['edges'], 7, K_TO[n])[0].astype(np.float32)
    full = range_means(d['sums'], d['counts'], d['edges'], 7, None)[0]
    parts = []
    for a, b in phases:
        m, ok = range_means(d['sums'], d['counts'], d['edges'], a, b)
        m[~ok] = full[~ok]  # 該段沒有窗口（棋局太短）時用整盤平均代替
        parts.append(m)
    return np.concatenate(parts, 1).astype(np.float32)


def beta_ll(xc, nc, xq_seq, p0, tau):
    """二元特徵的 Beta 先驗序列預測對數機率。xc／nc：候選的 1 次數／總次數 (C,)；xq_seq：題目各盤的 0／1。"""
    ll = np.zeros(len(xc))
    s1 = s0 = 0
    for x in xq_seq:
        a1, a0 = xc + tau * p0 + s1, (nc - xc) + tau * (1 - p0) + s0
        ll += np.log((a1 if x else a0) / (a1 + a0))
        s1, s0 = s1 + x, s0 + (1 - x)
    return ll


def meta_terms(cg, qg, hd, blk, loglen, st):
    """回傳 (讓子, 各讓子程度下的執黑, log 手數) 三個 (題數, 候選數) 的對數機率。"""
    C, Q = len(cg), len(qg)
    h_x = np.array([hd[g].sum() for g in cg], float)
    h_n = np.array([len(g) for g in cg], float)
    bx = {v: np.array([blk[g][hd[g] == v].sum() for g in cg], float) for v in (0, 1)}
    bn = {v: np.array([(hd[g] == v).sum() for g in cg], float) for v in (0, 1)}
    L_h, L_c, L_l = np.zeros((Q, C)), np.zeros((Q, C)), np.zeros((Q, C))
    s = np.array([loglen[g].sum() for g in cg])
    pv = 1 / (1 / st['vb'] + h_n / st['vw'])
    pm = pv * (st['mu'] / st['vb'] + s / st['vw'])
    for qi, g in enumerate(qg):
        L_h[qi] = beta_ll(h_x, h_n, hd[g], st['p_hd'], st['tau_hd'])
        for v in (0, 1):
            sel = blk[g][hd[g] == v]
            if len(sel):
                L_c[qi] += beta_ll(bx[v], bn[v], sel, st['p_blk'][v], st['tau_blk'])
        var = pv + st['vw'] / len(g)
        L_l[qi] = -0.5 * ((loglen[g].mean() - pm) ** 2 / var + np.log(var))
    return L_h, L_c, L_l


def meta_stats(rows_groups, hd, blk, loglen):
    """用另一池候選（每人 10 盤）估計先驗：比例、Beta 集中度（動差法）、log 手數的人間與人內變異。"""
    n = np.array([len(g) for g in rows_groups], float)
    allr = np.concatenate(rows_groups)

    def tau_of(x, n):
        p = x.sum() / n.sum()
        ratio = np.var(x) / (np.mean(n) * p * (1 - p))
        rho = max((ratio - 1) / (np.mean(n) - 1), 1e-3)
        return p, 1 / rho - 1

    p_hd, tau_hd = tau_of(np.array([hd[g].sum() for g in rows_groups], float), n)
    _, tau_blk = tau_of(np.array([blk[g].sum() for g in rows_groups], float), n)
    p_blk = {v: blk[allr][hd[allr] == v].mean() for v in (0, 1)}
    m = np.array([loglen[g].mean() for g in rows_groups])
    vw = np.mean([loglen[g].var(ddof=1) for g in rows_groups])
    vb = max(m.var() - vw / n.mean(), 1e-4)
    return dict(p_hd=p_hd, tau_hd=tau_hd, p_blk=p_blk, tau_blk=tau_blk, mu=m.mean(), vb=vb, vw=vw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--dump', default='')
    args = ap.parse_args()

    idx, _, moves = load_cache('data/cache/tests_1111')
    assert (idx.index.values == np.arange(len(idx))).all()
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    hd = idx.hd.values.astype(int)
    blk = (col == 'B').astype(int)
    loglen = np.log(idx.n_moves.values.astype(float))
    w = json.load(open('data/split/habits2_weights.json'))
    X = {}
    for n, folder in MODELS.items():
        d = np.load(f'{R}/{folder}/final_b_tests1111.npz', allow_pickle=True)
        assert (d['key'].astype(str) == keys).all(), f'{n} 的測試向量和快取順序對不上'
        for v, ph in VARIANTS.items():
            X[n, v] = vectors(d, n, ph)
    print(f'模型 {list(MODELS)}；向量版本 {list(VARIANTS)}', flush=True)

    cand = {p: idx[(idx.pool == p) & (idx.kind == 'cand')] for p in POOLS}
    prow = {p: [g.index.to_numpy() for _, g in cand[p].groupby('key', sort=False)] for p in POOLS}
    assert all(len(prow[p]) == 600 and all(len(r) == 10 for r in prow[p]) for p in POOLS)

    res = {}
    for p in POOLS:
        o = POOLS[1 - POOLS.index(p)]
        rows_p = np.sort(np.concatenate(prow[p]))
        rows_o = np.concatenate(prow[o])
        local = np.full(len(idx), -1)
        local[rows_p] = np.arange(len(rows_p))
        mats = game_matrices(idx, moves, rows_p, True)
        mst = meta_stats(prow[o], hd, blk, loglen)
        print(f'{p} 先驗：HD=1 比例 {mst["p_hd"]:.3f}、集中度 {mst["tau_hd"]:.1f}；執黑集中度 {mst["tau_blk"]:.1f}；'
              f'log 手數人間 {mst["vb"]:.4f}、人內 {mst["vw"]:.4f}', flush=True)
        for d in range(args.draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow[p]]
            rng2 = np.random.default_rng(1000 + d)
            perms_o = [rng2.permutation(10) for _ in prow[o]]
            for k in KS:
                cg = [prow[p][i][perms[i][k:]] for i in range(600)]
                qg = [prow[p][i][perms[i][:k]] for i in range(600)]
                coh = [prow[o][j][perms_o[j][:k]] for j in range(600)]
                sims = group_sims(mats, [local[g].tolist() for g in cg], [local[g].tolist() for g in qg])
                Hr = rz(sum(w[g] * sims[g] for g in GROUPS if w.get(g)))
                enroll = np.concatenate(cg)
                one, hub = {}, {}
                for v in VARIANTS:
                    one[v] = []
                    for i, n in enumerate(MODELS):
                        if n in K_TO and v != '整盤':  # 開局專練模型三個版本的向量相同，直接沿用
                            one[v].append(one['整盤'][i])
                            continue
                        parts = [(X[n, v][rows_o], keys[rows_o], col[rows_o]), (X[n, v][enroll], keys[enroll], col[enroll])]
                        st = plda.fit(np.concatenate([a for a, _, _ in parts]).astype(np.float64),
                                      np.concatenate([b for _, b, _ in parts]), np.concatenate([c for _, _, c in parts]), args.alpha)
                        Y = plda.transform(X[n, v].astype(np.float64), col, st)
                        one[v].append(rz(plda.scores(Y, cg, qg, st['lam'])))
                        if v == '整盤':
                            Zc = rz(plda.scores(Y, cg, coh, st['lam']))
                            hub.setdefault('mean', []).append(Zc.mean(0))
                            hub.setdefault('std', []).append(Zc.std(0))
                L_h, L_c, L_l = meta_terms(cg, qg, hd, blk, loglen, mst)
                a0 = 2 + 2 * k

                def put(name, S):
                    res.setdefault(name, {})[p, d, k] = qscore(S)

                V = rz(sum(one['整盤']) / len(MODELS))
                base = Hr + a0 * V
                put('A 基準', base)
                for b in [0.25, 0.5, 1, 1.5, 2, 3]:
                    put(f'B 讓子 b={b}', base + b * L_h)
                    put(f'B 讓子+執黑 b={b}', base + b * (L_h + L_c))
                    put(f'B 讓子+執黑+手數 b={b}', base + b * (L_h + L_c + L_l))
                for v in ['兩段', '三段']:
                    Vv = rz(sum(one[v]) / len(MODELS))
                    for da in [-2, 0, 2, 4]:
                        put(f'C {v} a=基準{da:+d}', Hr + (a0 + da) * Vv)
                for beta in [0.25, 0.5, 1.0]:
                    Vd = rz(sum(z - beta * m for z, m in zip(one['整盤'], hub['mean'])) / len(MODELS))
                    put(f'D 扣平均 β={beta}', Hr + a0 * Vd)
                Vz = rz(sum((z - m) / (s + 1e-6) for z, m, s in zip(one['整盤'], hub['mean'], hub['std'])) / len(MODELS))
                put('D z 標準化', Hr + a0 * Vz)
            print(f'{p} 第 {d + 1} 次抽樣完成', flush=True)

    units = [(p, d) for p in POOLS for d in range(args.draws)]
    arr = {name: np.stack([np.concatenate([v[p, d, k] for k in KS]) for p, d in units]) for name, v in res.items()}
    qsize = np.stack([np.repeat(KS, 600) for _ in units])
    if args.dump:
        np.savez(args.dump, qsize=qsize, **arr)
    base = arr['A 基準']
    out = []
    for name, a in arr.items():
        diff = a - base
        unit = diff.mean(1)
        se = unit.std(ddof=1) / np.sqrt(len(units)) if name != 'A 基準' else 0.0
        half = len(units) // 2
        out.append((name, a.mean(), *[a[qsize == s].mean() for s in KS], a[:half].mean(), a[half:].mean(),
                    diff.mean(), se, int((unit > 0).sum()), *[diff[qsize == s].mean() for s in KS]))
    df = pd.DataFrame(out, columns=['設定', '分數', '1盤', '2盤', '3盤', '5盤', 'public', 'private', '差', '標準誤', '較高單位'] +
                      [f'差{s}盤' for s in KS])
    pd.set_option('display.width', 250, 'display.max_rows', 200, 'display.max_columns', 30, 'display.float_format', lambda x: f'{x:.4f}')
    print(f'\n每池 600 題 × 4 種盤數、{args.draws} 次抽樣，共 {len(units)} 個單位；差＝對 A 基準的成對差，標準誤以單位計')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
