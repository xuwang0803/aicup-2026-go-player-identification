"""把第二十六版 d 的總分拆成各組成分，存成 float32（只讀 . 的檔案，不寫回去）。
組法和 experiments/excl/v24_add.py 完全相同：
  SS = rz(B16 + sum_g gamma_g * rz(mean_m rz(member_m)) + o*O) + z*Z
v26d：E17 12、sg 2.5、短段 1.5、KG 4、PB 40（每手版 16 個）、AD 12、JS 2.5、LM 60（lm31~36 w3/w10），o 8，z 0.3125。
另外多存 LM4（lm41~46，第二十六版 e 的候選）供「LM 變強」的實測校準用，不進 v26d 總分。
輸出：out/comp_v26d.npz，鍵「組|池|抽樣|k」。
"""
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/excl')
import numpy as np
from cache import load_cache
from kgfeat import kg_scores, load_kg
from selftest_open import rz
from selftest_v6add import OPEN_CACHE, splits

OUT = 'scratch/big_levers/out/'
t0 = time.time()
R = 'runs/'
K_ = R + 'kg/'
idx = load_cache('data/cache/tests_1111')[0]
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
n = len(idx)
F = np.concatenate([load_kg([K_ + 'feats_pub_cand.npz', K_ + 'feats_pri_all.npz'], n, hits=True)[0],
                    load_kg([K_ + 'feats_pub_cand_opp.npz', K_ + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
FILES = ['heads_phase', 'heads_late', 'heads_e17b', 'heads_sgM8', 'heads_sgE17M8', 'heads_sgM4', 'heads_sgE17M8b', 'kgx_A_heads_kgA_mlpc256',
         'kgx_A_heads_kgA_mlpc256_s1', 'heads_kgR5', 'heads_kgR11', 'heads_kgRF', 'kgx_B_plda_kgAd', 'joseki/head_jsn4pg']
FILES += [f'kgx_B_pldatr_s1_{L}_w{w}' for L in ['trunkfinal', 'b5', 'b11', 'b8', 'b14', 'r5k_trunkfinal', 'r5k_b5', 'r5k_b11'] for w in [3, 10]]
FILES += [f'lm/kgx_B_pldatr_lm{t}_w{w}' for t in [31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46] for w in [3, 10]]
PB = [f'kgTS{x}w{w}' for w in [3, 10] for x in ['F', '5', '11', '8', '14']] + [f'kgTSK{x}w{w}' for w in [3, 10] for x in ['F', '5', '11']]
GROUPS = {'E17': (12.0, ['sgE17', 'sgE17b', 'sgE17M8', 'sgE17M8b']),
          'sg': (2.5, ['sg', 'sg12', 'sg11', 'sg13', 'sg14', 'sg15', 'sgM8']),
          '短段': (1.5, ['sgM8', 'sgM4']),
          'KG': (4.0, ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgRF', 'kgR5', 'kgR11']),
          'PB': (40.0, PB),
          'AD': (12.0, ['kgAdP']),
          'JS': (2.5, ['JSn4pgjp', 'JSn4pgjr', 'JSn4pgjf', 'JSn4pggf', 'JSn4pgjn']),
          'LM': (60.0, [f'kgLMlm{t}w{w}' for t in [31, 32, 33, 34, 35, 36] for w in [3, 10]])}
EXTRA = {'LM4': [f'kgLMlm{t}w{w}' for t in [41, 42, 43, 44, 45, 46] for w in [3, 10]]}
need = set(h for _, hs in GROUPS.values() for h in hs) | set(h for hs in EXTRA.values() for h in hs)
where = {}
for f in FILES:
    with np.load(R + f + '.npz') as z:
        for k in z.files:
            h = k.split('|')[0]
            if h in need and k.split('|')[1] == '1500':
                where.setdefault(h, f)
miss = need - set(where)
assert not miss, f'找不到：{miss}'
O = np.load(OPEN_CACHE)
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
handles = {f: np.load(R + f + '.npz') for f in set(where.values())}
out = {}
for (p, d, k), (cg, qg) in splits(idx, 3).items():
    key = f'{p}|{d}|{k}'
    out[f'B16|{key}'] = B16[key].astype(np.float32)
    out[f'O|{key}'] = np.asarray(O[key], dtype=np.float32)
    out[f'Z|{key}'] = rz(kg_scores(F, keys, col, cg, qg, 0.01)).astype(np.float32)
    cache = {}
    for g, hs in list((g, hs) for g, (_, hs) in GROUPS.items()) + list(EXTRA.items()):
        for h in hs:
            if h not in cache:
                cache[h] = rz(handles[where[h]][f'{h}|1500|{key}'].astype(np.float64))
        out[f'{g}|{key}'] = rz(sum(cache[h] for h in hs) / len(hs)).astype(np.float32)
    print(key, f'{time.time() - t0:.0f} 秒', flush=True)
np.savez(OUT + 'comp_v26d.npz', **out)
print('完成', len(out), f'{time.time() - t0:.0f} 秒')
