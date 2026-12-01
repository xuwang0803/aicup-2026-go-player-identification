"""候選池自我測驗（合規版）：新模型加進第四版設定有沒有幫助。第四版＝9 個模型（held+self、開局無色、a＝2＋2×盤數）
＋讓先比例 b=1.5＋對手 PLDA（sg、sg12）c=0.5；每池只用自己的候選與保留玩家（官方 Q10）。抽樣方式和 selftest_v4.py 相同。
用法: python -I experiments/selftest_add.py 短名=資料夾[:起手-止手] [...] [--draws 3] [--dump runs/dump_add_<短名>.npz]
例：sgMid=v2_sgMid_s24:40-100（只取第 40～100 手）、sgM64=v2_sgM64_s21（整盤）
"""
import argparse
import json
import sys

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import pandas as pd

import plda
from cache import load_cache
from embed import range_means
from habits2 import GROUPS, game_matrices, group_sims
from meta import hd_loglik, hd_prior
from selftest_x import KS, MODELS, POOLS, R, qscore, rz

BASE = dict(MODELS, sg15='v2_sg_s15')
RANGE = {'sgE17': (7, 40)}
OPP = ['sg', 'sg12']
HELD_MAX = 40


def vec(d, rng_):
    return range_means(d['sums'], d['counts'], d['edges'], *rng_)[0].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('new', nargs='*')  # 不給新模型時只算第四版（配 --save_base 用）
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--dump', default='')
    ap.add_argument('--save_base', default='')  # 另存第四版每個（池, 抽樣, 盤數）的完整分數矩陣，給 ttf_fuse.py 等合併實驗用
    ap.add_argument('--habit_indep', action='store_true')  # 開局習慣的 IDF 與標準化只用候選估（每題獨立，src/habits2.group_sims）
    ap.add_argument('--save_parts', default='')  # 另存 --save_base 那個分數的四個部分（Hr、V、HD、OPP），基準＝Hr＋(2＋2k)·V＋1.5·HD＋0.5·OPP
    args = ap.parse_args()
    models, ranges = dict(BASE), dict(RANGE)
    base_S, parts = {}, {}
    new = []
    for s in args.new:
        name, rest = s.split('=')
        folder, _, r = rest.partition(':')
        models[name] = folder
        if r:
            a, b = r.split('-')
            ranges[name] = (int(a), int(b))
        new.append(name)

    idx, _, moves = load_cache('data/cache/tests_1111')
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    ocol = np.where(col == 'B', 'W', 'B')
    hd = idx.hd.values.astype(int)
    w = json.load(open('data/split/habits2_weights.json'))
    idx_tr = load_cache('data/cache/train')[0]
    X, XH, O = {}, {}, {}
    sel = rows_h = pid_h = col_h = None
    for n, folder in models.items():
        f = np.load(f'{R}/{folder}/final_b_tests1111.npz', allow_pickle=True)
        assert (f['key'].astype(str) == keys).all(), f'{n} 的測試向量和快取順序對不上'
        X[n] = vec({k: f[k] for k in ['sums', 'counts', 'edges']}, ranges.get(n, (7, None)))
        h = np.load(f'{R}/{folder}/final_b_heldout.npz', allow_pickle=True)
        assert str(h['ckpt']) == str(f['ckpt']), f'{n} 的保留玩家向量和測試向量不是同一個模型'
        hc = h['counts']
        if sel is None:  # 和 selftest_c.py、selftest_v4.py 相同的保留玩家抽樣（第一個模型是 P）
            rows_h = h['rows']
            info = idx_tr.iloc[rows_h]
            keep = np.flatnonzero((hc.sum(1) > 0) & (info.hd.values <= 1) & (info.n_moves.values >= 100))
            rng = np.random.default_rng(0)
            pk = info.player_id.values[keep]
            sel = np.sort(np.concatenate([rng.permutation(keep[pk == p])[:HELD_MAX] for p in np.unique(pk)]))
            pid_h, col_h = info.player_id.values[sel].astype(str), info.color.values[sel]
        assert (h['rows'] == rows_h).all()
        XH[n] = vec({'sums': h['sums'][sel], 'counts': hc[sel], 'edges': h['edges']}, ranges.get(n, (7, None)))
        del h
        if n in OPP:
            e = np.load(f'{R}/{folder}/final_b_tests1111_opp.npz', allow_pickle=True)
            assert (e['key'].astype(str) == keys).all() and bool(e['opp']) and str(e['ckpt']) == str(f['ckpt'])
            O[n] = vec(e, (7, None))
    print(f'第四版模型 {list(BASE)}；新模型 {new}（手數範圍 {[ranges.get(n, (7, None)) for n in new]}）', flush=True)

    cand = {p: idx[(idx.pool == p) & (idx.kind == 'cand')] for p in POOLS}
    prow = {p: [g.index.to_numpy() for _, g in cand[p].groupby('key', sort=False)] for p in POOLS}
    res = {}
    for p in POOLS:
        rows_p = np.sort(np.concatenate(prow[p]))
        local = np.full(len(idx), -1)
        local[rows_p] = np.arange(len(rows_p))
        mats = game_matrices(idx, moves, rows_p, True)
        for d in range(args.draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow[p]]
            for k in KS:
                cg = [prow[p][i][perms[i][k:]] for i in range(600)]
                qg = [prow[p][i][perms[i][:k]] for i in range(600)]
                sims = group_sims(mats, [local[g].tolist() for g in cg], [local[g].tolist() for g in qg], args.habit_indep)
                Hr = rz(sum(w[g] * sims[g] for g in GROUPS if w.get(g)))
                enroll = np.concatenate(cg)
                one = {}
                for n in models:
                    st = plda.fit(np.concatenate([XH[n], X[n][enroll]]).astype(np.float64), np.concatenate([pid_h, keys[enroll]]),
                                  np.concatenate([col_h, col[enroll]]), args.alpha)
                    one[n] = rz(plda.scores(plda.transform(X[n].astype(np.float64), col, st), cg, qg, st['lam']))
                zo = []
                for n in OPP:
                    st = plda.fit(O[n][enroll].astype(np.float64), keys[enroll], ocol[enroll], args.alpha)
                    zo.append(rz(plda.scores(plda.transform(O[n].astype(np.float64), ocol, st), cg, qg, st['lam'])))
                extra = 1.5 * hd_loglik(cg, qg, hd, *hd_prior(cg, hd)) + 0.5 * rz(sum(zo) / len(zo))
                a0 = 2 + 2 * k

                def put(name, S):
                    res.setdefault(name, {})[p, d, k] = qscore(S)

                def ens(ms):
                    return Hr + a0 * rz(sum(one[n] for n in ms) / len(ms)) + extra

                put('第四版', ens(list(BASE)))
                if args.save_base:  # 有給新模型時，存的是加入新模型後的分數
                    base_S[f'{p}|{d}|{k}'] = ens(list(BASE) + new).astype(np.float32)
                if args.save_parts:
                    ms = list(BASE) + new
                    parts.update({f'Hr|{p}|{d}|{k}': Hr.astype(np.float32), f'V|{p}|{d}|{k}': rz(sum(one[n] for n in ms) / len(ms)).astype(np.float32),
                                  f'HD|{p}|{d}|{k}': hd_loglik(cg, qg, hd, *hd_prior(cg, hd)).astype(np.float32), f'OPP|{p}|{d}|{k}': rz(sum(zo) / len(zo)).astype(np.float32)})
                for n in new:
                    put(f'第四版+{n}', ens(list(BASE) + [n]))
                    put(f'{n} 單獨（只用 v2）', one[n])
                if len(new) > 1:
                    put('第四版+' + '+'.join(new), ens(list(BASE) + new))
            print(f'{p} 第 {d + 1} 次抽樣完成', flush=True)

    units = [(p, d) for p in POOLS for d in range(args.draws)]
    arr = {name: np.stack([np.concatenate([v[p, d, k] for k in KS]) for p, d in units]) for name, v in res.items()}
    qsize = np.stack([np.repeat(KS, 600) for _ in units])
    if args.dump:
        np.savez(args.dump, qsize=qsize, **arr)
    if args.save_base:
        np.savez(args.save_base, **base_S)
    if args.save_parts:
        np.savez(args.save_parts, **parts)
    ref = arr['第四版']
    out = []
    for name, a in arr.items():
        diff = a - ref
        unit = diff.mean(1)
        se = unit.std(ddof=1) / np.sqrt(len(units))
        half = len(units) // 2
        out.append((name, a.mean(), *[a[qsize == s].mean() for s in KS], a[:half].mean(), a[half:].mean(),
                    diff.mean(), se, int((unit > 0).sum()), *[diff[qsize == s].mean() for s in KS]))
    df = pd.DataFrame(out, columns=['設定', '分數', '1盤', '2盤', '3盤', '5盤', 'public', 'private', '差', '標準誤', '較高單位'] +
                      [f'差{s}盤' for s in KS])
    pd.set_option('display.width', 250, 'display.max_rows', 100, 'display.max_columns', 30, 'display.float_format', lambda x: f'{x:.4f}')
    print(f'\n每池 600 題 × 4 種盤數、{args.draws} 次抽樣，共 {len(units)} 個單位；差＝對第四版的成對差，標準誤以單位計'
          f'（加入標準：差 ≥ +0.001、> 2 倍標準誤、6 個單位至少 5 個較高）')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
