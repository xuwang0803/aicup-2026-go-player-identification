"""以第十八版 b 為基準，一個新設定對它的成對差：同時印 6 個（池, 抽樣）單位的標準誤，以及以候選為單位的標準誤
（每位候選 12 題＝3 次抽樣 × k＝1、2、3、5 的差先平均，再對 600 位算；同一池 3 次抽樣共用候選與棋局，6 單位算法會低估）。
新設定的寫法和 v18b_add.py 的 --cfg 相同：「組:γ:頭,頭;組:γ:頭」，γ=0 表示整組拿掉。--heads 是 runs 底下另外要讀的分數檔。
用法: python -I -X utf8 experiments/selftest_v17v18/cand_se_add.py --heads heads_x.npz,... --cfg "PB:16:頭,頭,..."
"""
import argparse
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
from cache import load_cache
from kgfeat import kg_scores, load_kg
from selftest_open import qscore, rz
from selftest_v6add import OPEN_CACHE, splits
from selftest_v9add import V9

R = 'runs/'
ap = argparse.ArgumentParser()
ap.add_argument('--heads', default='')
ap.add_argument('--cfg', required=True)
ap.add_argument('--base', default='')  # 基準也可以改寫（寫法同 --cfg）；預設＝第十八版 b
args = ap.parse_args()
idx = load_cache('data/cache/tests_1111')[0]
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
F = np.concatenate([load_kg([R + 'kg/feats_pub_cand.npz', R + 'kg/feats_pri_all.npz'], len(idx), hits=True)[0],
                    load_kg([R + 'kg/feats_pub_cand_opp.npz', R + 'kg/feats_pri_all_opp.npz'], len(idx), hits=False)[0]], 1)
H = {}
base_files = ['heads_phase', 'heads_late', 'heads_e17b', 'heads_sgM8', 'heads_sgE17M8', 'heads_sgM4', 'heads_sgE17M8b', 'kgx_A_heads_kgA_mlpc256', 'kgx_A_heads_kgA_mlpc256_s1',
              'heads_kgR5', 'heads_kgR11', 'heads_kgRF', 'kgx_B_plda_res_b5', 'kgx_B_plda_res_b11', 'kgx_B_plda_res_trunkfinal', 'kgx_B_plda_kgAd', 'kgx_B_plda_res_b8', 'kgx_B_plda_res_b14',
              'kgx_B_plda_res_b5_a3', 'kgx_B_plda_res_b11_a3', 'kgx_B_plda_res_trunkfinal_a3', 'kgx_B_plda_res_b8_a3', 'kgx_B_plda_res_b14_a3']
for f in [b + '.npz' for b in base_files] + list(filter(None, args.heads.split(','))):
    with np.load(R + f) as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
O = np.load(OPEN_CACHE)
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
V10 = dict(V9, sg=(V9['sg'][0], V9['sg'][1] + ['sgM8']))
V11 = dict(V10, E17=(V10['E17'][0], V10['E17'][1] + ['sgE17M8']))
V12 = dict(V11, 短段=(2.0, ['sgM8', 'sgM4']))
V14 = dict(V12, E17=(V11['E17'][0], V11['E17'][1] + ['sgE17M8b']))
V17 = dict(V14, sg=(2.0, V14['sg'][1]), KG=(8.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgRF', 'kgR5', 'kgR11']), PB=(11.0, ['kgRPF', 'kgRP5', 'kgRP11']), AD=(5.0, ['kgAdP']))
V18b = dict(V17, PB=(16.0, ['kgRPF', 'kgRP5', 'kgRP11', 'kgRPFa3', 'kgRP5a3', 'kgRP11a3', 'kgRP8', 'kgRP14', 'kgRP8a3', 'kgRP14a3']))
def apply(base, spec):
    out = dict(base)
    for part in filter(None, spec.split(';')):
        grp, gm, hs = part.split(':')
        if float(gm) == 0:
            out.pop(grp)
        else:
            out[grp] = (float(gm), hs.split(','))
    return out


BASE = apply(V18b, args.base)
NEW = apply(BASE, args.cfg)
diff = {p: np.zeros(600) for p in ['public', 'private']}
unit, tot = {}, {'base': [], 'new': []}
for (p, d, k), (cg, qg) in splits(idx, 3).items():
    key = f'{p}|{d}|{k}'
    Z = 1.25 * rz(kg_scores(F, keys, col, cg, qg, 0.01))
    q = {}
    for name, groups in [('base', BASE), ('new', NEW)]:
        heads = sum(gm * rz(sum(rz(H[f'{h}|1500|{key}'].astype(np.float64)) for h in hs) / len(hs)) for gm, hs in groups.values())
        q[name] = qscore(rz(B16[key].astype(np.float64) + heads + 5 * O[key]) + Z)
        tot[name].append(q[name].mean())
    diff[p] += (q['new'] - q['base']) / 12  # 第 i 題就是第 i 位候選出的題
    unit.setdefault((p, d), []).append((q['new'] - q['base']).mean())
print(f"基準 {np.mean(tot['base']):.4f}（第十八版 b 是 0.7299），新設定 {np.mean(tot['new']):.4f}")
du = np.array([np.mean(v) for v in unit.values()])
print(f'6 個（池, 抽樣）單位：平均 {du.mean():+.5f}，標準誤 {du.std(ddof=1) / np.sqrt(6):.5f}，{int((du > 0).sum())}／6')
for p in ['public', 'private']:
    x = diff[p]
    print(f'{p} 以候選為單位：平均 {x.mean():+.5f}，標準誤 {x.std(ddof=1) / np.sqrt(600):.5f}，候選差>0 {int((x > 0).sum())}、<0 {int((x < 0).sum())}、=0 {int((x == 0).sum())}')
x = np.concatenate([diff['public'], diff['private']])
print(f'兩池合併：平均 {x.mean():+.5f}，標準誤 {x.std(ddof=1) / np.sqrt(1200):.5f}，t = {x.mean() / (x.std(ddof=1) / np.sqrt(1200)):.2f}')
