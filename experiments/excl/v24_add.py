"""以第二十四版為基準的比較工具：可以換組內成員、改權重、加組或刪組。每個設定印兩種分數：
(1) 原本的自我測驗（600×600、不重排；和 v21_add.py 相同算法），對第二十四版的差、6 單位標準誤、候選單位 t；
(2) 擬真流程：結構 D' 的模擬題目（每池每抽樣 NSET 組 400 題，固定種子）＋分群互斥（G235、G13，T×0.5、λ0.75、1,000 次；T_k 各設定自己用最大概似求），
    新題 qscore 對第二十四版的差（6 單位標準誤、較高單位數、以題為單位的 t）。
設定寫法同 v21_add.py：--cfg "名稱|組:γ:頭,頭;o:值;z:值"，γ＝0 表示整組拿掉，組名不存在就是新加一組。--heads 是 runs 底下另外要讀的分數檔。
用法: python -I -X utf8 experiments/excl/v24_add.py --heads 檔,檔 --cfg "名稱|PB:40:頭,..." [--nset 4]
"""
import argparse
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/excl')
import numpy as np
from cache import load_cache
from excl_lib import rerank_groups
from kgfeat import kg_scores, load_kg
from selftest_open import V5, rz
from selftest_v6add import OPEN_CACHE, splits

t0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument('--heads', default='')
ap.add_argument('--cfg', action='append', default=[])
ap.add_argument('--nset', type=int, default=4)
ap.add_argument('--tk', default='')  # 固定 T_k（1／2／3／5 盤，逗號分隔），所有設定共用；空白＝每個設定自己用最大概似求
ap.add_argument('--fine', action='store_true')  # 最大概似的溫度格點改成約 1% 間距（0.05～1.0 共 301 點，同 excl_combo.py）
ap.add_argument('--seed', type=int, default=4242)  # 模擬題目的種子
ap.add_argument('--base', default='第二十四版')  # 差值的基準設定名稱（可以是某個 --cfg 的名稱）
args = ap.parse_args()
R = 'runs/'
K_ = R + 'kg/'
POOLS, DRAWS, KS = ['public', 'private'], [0, 1, 2], [1, 2, 3, 5]
idx = load_cache('data/cache/tests_1111')[0]
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
n = len(idx)
F = np.concatenate([load_kg([K_ + 'feats_pub_cand.npz', K_ + 'feats_pri_all.npz'], n, hits=True)[0],
                    load_kg([K_ + 'feats_pub_cand_opp.npz', K_ + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
FILES = ['heads_phase', 'heads_late', 'heads_e17b', 'heads_sgM8', 'heads_sgE17M8', 'heads_sgM4', 'heads_sgE17M8b', 'kgx_A_heads_kgA_mlpc256', 'kgx_A_heads_kgA_mlpc256_s1',
         'heads_kgR5', 'heads_kgR11', 'heads_kgRF', 'kgx_B_plda_kgAd']
FILES += [f'kgx_B_pldatr_res_{L}_{w}' for L in ['trunkfinal', 'b5', 'b11', 'b8', 'b14'] for w in ['w3', 'w10']]
FILES += [f'kgx_B_pldatr_r5k_{L}_{w}' for L in ['trunkfinal', 'b5', 'b11'] for w in ['w3', 'w10']]
H = {}
for f in [x + '.npz' for x in FILES] + list(filter(None, args.heads.split(','))):
    with np.load(R + f) as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
PB24 = [f'kgTP{x}{w}' for w in ['w3', 'w10'] for x in ['F', '5', '11', '8', '14']] + [f'kgTK{x}{w}' for w in ['w3', 'w10'] for x in ['F', '5', '11']]
V24 = {'E17': (12.0, ['sgE17', 'sgE17b', 'sgE17M8', 'sgE17M8b']), 'sg': (5.0, V5['sg'][1] + ['sgM8']), '短段': (1.5, ['sgM8', 'sgM4']),
       'KG': (8.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgRF', 'kgR5', 'kgR11']), 'PB': (40.0, PB24), 'AD': (12.0, ['kgAdP'])}
cfgs = {'第二十四版': (V24, 8.0, 0.625)}
for c in args.cfg:
    name, spec = c.split('|', 1)
    g, o, z = dict(V24), 8.0, 0.625
    for part in filter(None, spec.split(';')):
        if part.startswith('o:'):
            o = float(part[2:])
            continue
        if part.startswith('z:'):
            z = float(part[2:])
            continue
        grp, gm, hs = part.split(':')
        if float(gm) == 0:
            g.pop(grp)
        else:
            g[grp] = (float(gm), hs.split(','))
    cfgs[name] = (g, o, z)
O = np.load(OPEN_CACHE)
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
SS = {}
for (p, d, k), (cg, qg) in splits(idx, 3).items():
    key = f'{p}|{d}|{k}'
    Z = rz(kg_scores(F, keys, col, cg, qg, 0.01))
    Rz = {}
    for name, (groups, o, z) in cfgs.items():
        heads = 0
        for gm, hs in groups.values():
            for h in hs:
                if h not in Rz:
                    Rz[h] = rz(H[f'{h}|1500|{key}'].astype(np.float64))
            heads = heads + gm * rz(sum(Rz[h] for h in hs) / len(hs))
        SS[name, p, d, k] = rz(B16[key].astype(np.float64) + heads + o * O[key]) + z * Z
print(f'總分算完（{time.time() - t0:.0f} 秒）', flush=True)


def qs(M, ans):
    t = M[np.arange(len(M)), ans]
    r = (M > t[:, None]).sum(1)
    return np.where(r < 5, np.exp(-r.astype(np.float64)), 0.0)


TGRID = np.exp(np.linspace(np.log(0.05), np.log(1.0), 301)) if args.fine else np.exp(np.linspace(np.log(0.08), np.log(0.6), 41))


def fit_tk(name):
    if args.tk:
        return dict(zip(KS, map(float, args.tk.split(','))))
    out = {}
    for k in KS:
        v = []
        for T in TGRID:
            s = []
            for p in POOLS:
                for d in DRAWS:
                    L = SS[name, p, d, k] / T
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


QSETS = {(p, d): [gen(np.random.default_rng([POOLS.index(p), d, r, args.seed])) for r in range(args.nset)] for p in POOLS for d in DRAWS}
units = [(p, d) for p in POOLS for d in DRAWS]
plain, real = {}, {}
for name in cfgs:
    tk = fit_tk(name)
    plain[name] = {(p, d, k): qs(SS[name, p, d, k], np.arange(600)) for p in POOLS for d in DRAWS for k in KS}
    real[name] = {}
    for (p, d), sets in QSETS.items():
        real[name][p, d] = []
        for q in sets:
            M = np.stack([SS[name, p, d, k][c] for c, k in q])
            kk = np.array([k for _, k in q])
            ans = np.array([c for c, _ in q])
            real[name][p, d].append(qs(rerank_groups(M, kk, tk, 0.5, [[2, 3, 5], [1, 3]], [0.75, 0.75], 1000), ans))
    print(f'{name} 算完（T_k ' + '／'.join(f'{tk[k]:.3f}' for k in KS) + f'；{time.time() - t0:.0f} 秒）', flush=True)
B = args.base
for name in cfgs:
    du = np.array([np.mean([(plain[name][p, d, k] - plain[B][p, d, k]).mean() for k in KS]) for p, d in units])
    x = np.concatenate([sum((plain[name][p, d, k] - plain[B][p, d, k]) / 12 for d in DRAWS for k in KS) for p in POOLS])
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std() > 0 else 0.0
    st = np.mean([plain[name][key].mean() for key in plain[name]])
    ru = np.array([np.mean([s.mean() for s in real[name][u]]) - np.mean([s.mean() for s in real[B][u]]) for u in units])
    xq = np.concatenate([np.concatenate(real[name][u]) - np.concatenate(real[B][u]) for u in units])
    tq = xq.mean() / (xq.std(ddof=1) / np.sqrt(len(xq))) if xq.std() > 0 else 0.0
    rs = np.mean([np.mean([s.mean() for s in real[name][u]]) for u in units])
    print(f'{name}：自我測驗 {st:.4f} 差 {du.mean():+.4f}（6 單位標準誤 {du.std(ddof=1) / np.sqrt(6):.4f}，{int((du > 0).sum())}／6，候選單位 t {t:.2f}）｜'
          f'擬真＋分群互斥 {rs:.4f} 差 {ru.mean():+.4f}（6 單位標準誤 {ru.std(ddof=1) / np.sqrt(6):.4f}，{int((ru > 0).sum())}／6，public {ru[:3].mean():+.4f}、private {ru[3:].mean():+.4f}，題單位 t {tq:.2f}）；'
          f'換算 Public 約 {ru.mean() / 2:+.4f}', flush=True)
