"""以第十八版 b 為基準、可以「換成員／改權重／刪組」的比較（第十八版 b：KG 組 γ8 五顆（同第十七版）、PB 組 γ16 十個殘差 PLDA、AD 組 kgAdP γ5、開局習慣 5）。
由 v18_add.py 改寫：基準換成第十八版 b，開局習慣權重可用 --o 改（預設 5）。
用法: python -I -X utf8 v16_swap.py --heads runs 底下的檔,... --cfg "名稱|組:γ:頭,頭;組:γ:頭" [--cfg ...]
  組名用第十八版 b 的（E17、sg、C6、短段、KG、PB、AD），γ=0 表示整組拿掉；組名不存在就是新加一組。
  每個設定都和第十八版 b 本身比；第十八版 b 本身要重現 0.7299。"""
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
idx = load_cache('data/cache/tests_1111')[0]
n = len(idx)
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
F = np.concatenate([load_kg([K + 'feats_pub_cand.npz', K + 'feats_pri_all.npz'], n, hits=True)[0],
                    load_kg([K + 'feats_pub_cand_opp.npz', K + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
H = {}
for f in ['heads_phase.npz', 'heads_late.npz', 'heads_e17b.npz', 'heads_sgM8.npz', 'heads_sgE17M8.npz', 'heads_sgM4.npz', 'heads_kgZL.npz', 'heads_sgE17M8b.npz', 'kgx_A_heads_kgA_mlpc256.npz', 'kgx_A_heads_kgA_mlpc256_s1.npz', 'kgx_B_plda.npz', 'kgx_B_plda_b5.npz', 'kgx_B_plda_b11.npz', 'heads_kgL5.npz', 'heads_kgL11.npz', 'heads_kgR5.npz', 'heads_kgR11.npz', 'heads_kgRF.npz', 'kgx_B_plda_res_b5.npz', 'kgx_B_plda_res_b11.npz', 'kgx_B_plda_res_trunkfinal.npz', 'kgx_B_plda_kgAd.npz', 'heads_kgR5s1.npz', 'heads_kgR11s1.npz', 'heads_kgRFs1.npz', 'heads_kgR8.npz', 'heads_kgR14.npz', 'kgx_B_plda_res_b8.npz', 'kgx_B_plda_res_b14.npz', 'kgx_B_plda_res_b5_a3.npz', 'kgx_B_plda_res_b11_a3.npz', 'kgx_B_plda_res_trunkfinal_a3.npz', 'kgx_B_plda_res_b8_a3.npz', 'kgx_B_plda_res_b14_a3.npz']:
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
ap.add_argument('--cfg', action='append', default=[])
ap.add_argument('--o', type=float, default=5.0)
args = ap.parse_args()
for f in filter(None, args.heads.split(',')):
    with np.load(R + f) as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
V17 = dict(V16, KG=(8.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgRF', 'kgR5', 'kgR11']), PB=(11.0, ['kgRPF', 'kgRP5', 'kgRP11']), AD=(5.0, ['kgAdP']))
V18 = dict(V17, PB=(16.0, ['kgRPF', 'kgRP5', 'kgRP11', 'kgRPFa3', 'kgRP5a3', 'kgRP11a3', 'kgRP8', 'kgRP14', 'kgRP8a3', 'kgRP14a3']))
cfgs = {'第十八版 b': V18}
for c in args.cfg:
    name, spec = c.split('|', 1)
    g = dict(V18)
    for part in filter(None, spec.split(';')):
        grp, gm, hs = part.split(':')
        if float(gm) == 0:
            g.pop(grp)
        else:
            g[grp] = (float(gm), hs.split(','))
    cfgs[name] = g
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
        res[name, p, d, k] = qscore(rz(B16[key].astype(np.float64) + heads + (5.0 if name == '第十八版 b' else args.o) * O[key]) + 1.25 * Z).mean()
units = [(p, d) for p in ['public', 'private'] for d in range(3)]
for name in cfgs:
    du = np.array([np.mean([res[name, p, d, k] - res['第十八版 b', p, d, k] for k in KS]) for p, d in units])
    dk = [np.mean([res[name, p, d, k] - res['第十八版 b', p, d, k] for p, d in units]) for k in KS]
    tot = np.mean([res[name, p, d, k] for p, d in units for k in KS])
    print(f'{name}: 分數 {tot:.4f} 差 {du.mean():+.4f}（標準誤 {du.std(ddof=1) / np.sqrt(6):.4f}，{int((du > 0).sum())}／6；public {du[:3].mean():+.4f}、private {du[3:].mean():+.4f}；每題 1／2／3／5 盤 ' + '／'.join(f'{x:+.4f}' for x in dk) + '）', flush=True)
