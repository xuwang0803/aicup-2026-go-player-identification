"""以第十六版為基準的比較（selftest_v9add.py 的開局習慣權重寫死 2，第十六版是 3，所以另寫）。
用法: python -I -X utf8 v16_add.py --heads runs 底下的檔,... [--join "KG=頭,頭;PB=頭"] [--sep "頭,頭" --gammas 1,2,3,4]（第十六版本身要重現 0.6686）"""
import argparse
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
from cache import load_cache
from kgfeat import kg_scores, load_kg
from selftest_open import KS, qscore, rz
from selftest_v6add import OPEN_CACHE, splits
from selftest_v9add import V9

R = 'runs/'
K = R + 'kg/'
RATIO = {1: 1.020, 2: 1.042, 3: 1.085, 5: 1.206}
idx = load_cache('data/cache/tests_1111')[0]
n = len(idx)
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
F = np.concatenate([load_kg([K + 'feats_pub_cand.npz', K + 'feats_pri_all.npz'], n, hits=True)[0],
                    load_kg([K + 'feats_pub_cand_opp.npz', K + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
H = {}
for f in ['heads_phase.npz', 'heads_late.npz', 'heads_e17b.npz', 'heads_sgM8.npz', 'heads_sgE17M8.npz', 'heads_sgM4.npz', 'heads_kgZL.npz', 'heads_sgE17M8b.npz', 'kgx_A_heads_kgA_mlpc256.npz', 'kgx_A_heads_kgA_mlpc256_s1.npz', 'kgx_B_plda.npz', 'kgx_B_plda_b5.npz', 'kgx_B_plda_b11.npz', 'heads_kgL5.npz', 'heads_kgL11.npz']:
    with np.load(R + f) as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
O = np.load(OPEN_CACHE)
V10 = dict(V9, sg=(V9['sg'][0], V9['sg'][1] + ['sgM8']))
V11 = dict(V10, E17=(V10['E17'][0], V10['E17'][1] + ['sgE17M8']))
V12 = dict(V11, 短段=(2.0, ['sgM8', 'sgM4']))
V13 = dict(V12, KG=(5.0, ['kgZL']))
V14 = dict(V13, E17=(V13['E17'][0], V13['E17'][1] + ['sgE17M8b']))
V15 = dict(V14, KG=(6.0, ['kgA_mlpc256', 'kgA_mlpc256_s1']), PB=(3.0, ['kgB_plda']))
V16 = dict(V15, sg=(2.0, V15['sg'][1]), KG=(6.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgL5', 'kgL11']), PB=(5.0, ['kgB_plda', 'kgPL5', 'kgPL11']))
ap = argparse.ArgumentParser()
ap.add_argument('--heads', default='')
ap.add_argument('--join', default='')
ap.add_argument('--sep', default='')
ap.add_argument('--gammas', default='1,2,3,4')
args = ap.parse_args()
for f in filter(None, args.heads.split(',')):
    with np.load(R + f) as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
V16 = dict(V15, sg=(2.0, V15['sg'][1]), KG=(6.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgL5', 'kgL11']), PB=(5.0, ['kgB_plda', 'kgPL5', 'kgPL11']))
cfgs = {'第十六版': V16}
for part in filter(None, args.join.split(';')):
    g, hs = part.split('=')
    cfgs[f'{hs} 加進 {g} 組'] = dict(V16, **{g: (V16[g][0], V16[g][1] + hs.split(','))})
for h in filter(None, args.sep.split(',')):
    for gm in [float(x) for x in args.gammas.split(',')]:
        cfgs[f'+{h} 另一組 γ{gm:g}'] = dict(V16, **{'新' + h: (gm, [h])})
res = {}
for (p, d, k), (cg, qg) in splits(idx, 3).items():
    key = f'{p}|{d}|{k}'
    Z = rz(kg_scores(F, keys, col, cg, qg, 0.01))
    Rz = {}
    for name, groups in cfgs.items():
        heads = 0
        for gm, hs in groups.values():
            for h in hs:
                if h not in Rz:
                    Rz[h] = rz(H[f'{h}|1500|{key}'].astype(np.float64))
            heads = heads + gm * rz(sum(Rz[h] for h in hs) / len(hs))
        res[name, p, d, k] = qscore(rz(B16[key].astype(np.float64) + heads + 3 * O[key]) + 1.25 * Z).mean()
units = [(p, d) for p in ['public', 'private'] for d in range(3)]
for name in cfgs:
    du = np.array([np.mean([res[name, p, d, k] - res['第十六版', p, d, k] for k in KS]) for p, d in units])
    dk = [np.mean([res[name, p, d, k] - res['第十六版', p, d, k] for p, d in units]) for k in KS]
    tot = np.mean([res[name, p, d, k] for p, d in units for k in KS])
    print(f'{name}: 分數 {tot:.4f} 差 {du.mean():+.4f}（標準誤 {du.std(ddof=1) / np.sqrt(6):.4f}，{int((du > 0).sum())}／6；public {du[:3].mean():+.4f}、private {du[3:].mean():+.4f}；每題 1／2／3／5 盤 ' + '／'.join(f'{x:+.4f}' for x in dk) + '）', flush=True)
