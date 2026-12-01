"""第十九版的權重重調：第十七版之後只調過 KataGo 那幾組（KG、PB、AD）與開局習慣，v2 模型那幾組（E17、sg、C6、短段）、
第十六版基準分數（B16）的比重、KataGo 15 維（Z）的權重都還是舊的。這裡把它們一起放進格點，兩池交叉驗證：
在一池挑最好的設定、看它在另一池（沒參與挑選）的增益，兩個方向平均就是不靠挑選偏差的估計。
總分 = rz(β·B16 ＋ Σ γ_組 · 組分數 ＋ o·開局習慣) ＋ z·rz(KataGo 15 維)，組分數＝組內成員各自每題標準化後平均再標準化（和 make_sub／v18b_add.py 相同）。
第十九版＝β 1、E17 4、sg 2、C6 2、短段 2、KG 8、PB 16、AD 5、o 5、z 1.25，要重現 0.7337。
用法: python -I -X utf8 experiments/selftest_v17v18/v19_grid.py [2|3]（不加參數＝第一輪 1,296 個設定；2＝第二輪，往格點邊緣外擴並一起調 KG、PB、開局習慣；3＝第三輪，再擴 z、PB、KG、AD；4＝第四輪，B16 固定 1 直接搜相對權重；line＝第四輪最好的設定單參數掃描；pubest＝第二十版對第十九版的 Public 換算）
"""
import itertools
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
from cache import load_cache
from kgfeat import kg_scores, load_kg
from selftest_open import KS, V5, qscore, rz
from selftest_v6add import OPEN_CACHE, splits

R = 'runs/'
K = R + 'kg/'
idx = load_cache('data/cache/tests_1111')[0]
n = len(idx)
keys, col = idx.key.to_numpy(dtype=str), idx.color.values
F = np.concatenate([load_kg([K + 'feats_pub_cand.npz', K + 'feats_pri_all.npz'], n, hits=True)[0],
                    load_kg([K + 'feats_pub_cand_opp.npz', K + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
FILES = ['heads_phase', 'heads_late', 'heads_e17b', 'heads_sgM8', 'heads_sgE17M8', 'heads_sgM4', 'heads_sgE17M8b', 'kgx_A_heads_kgA_mlpc256', 'kgx_A_heads_kgA_mlpc256_s1',
         'heads_kgR5', 'heads_kgR11', 'heads_kgRF', 'kgx_B_plda_res_b5', 'kgx_B_plda_res_b11', 'kgx_B_plda_res_trunkfinal', 'kgx_B_plda_kgAd', 'kgx_B_plda_res_b8', 'kgx_B_plda_res_b14',
         'kgx_B_plda_res_b5_a3', 'kgx_B_plda_res_b11_a3', 'kgx_B_plda_res_trunkfinal_a3', 'kgx_B_plda_res_b8_a3', 'kgx_B_plda_res_b14_a3',
         'kgx_B_plda_r5k_b5', 'kgx_B_plda_r5k_b11', 'kgx_B_plda_r5k_trunkfinal', 'kgx_B_plda_r5k_b5_a3', 'kgx_B_plda_r5k_b11_a3', 'kgx_B_plda_r5k_trunkfinal_a3']
H = {}
for f in FILES:
    with np.load(R + f + '.npz') as h:
        H.update({k: h[k] for k in h.files if k.split('|')[1] == '1500'})
O = np.load(OPEN_CACHE)
B16 = np.load(R + 'base_v4i_v11_sgE17M8b_S.npz')
GROUPS = {
    'E17': ['sgE17', 'sgE17b', 'sgE17M8', 'sgE17M8b'],
    'sg': V5['sg'][1] + ['sgM8'],
    'C6': V5['C6'][1],
    '短段': ['sgM8', 'sgM4'],
    'KG': ['kgA_mlpc256', 'kgA_mlpc256_s1', 'kgRF', 'kgR5', 'kgR11'],
    'PB': ['kgRPF', 'kgRP5', 'kgRP11', 'kgRPFa3', 'kgRP5a3', 'kgRP11a3', 'kgRP8', 'kgRP14', 'kgRP8a3', 'kgRP14a3',
           'kgKP5', 'kgKP11', 'kgKPF', 'kgKP5a3', 'kgKP11a3', 'kgKPFa3'],
    'AD': ['kgAdP'],
}
V19 = {'B': 1.0, 'E17': 4.0, 'sg': 2.0, 'C6': 2.0, '短段': 2.0, 'KG': 8.0, 'PB': 16.0, 'AD': 5.0, 'o': 5.0, 'z': 1.25}
units = [(p, d) for p in ['public', 'private'] for d in range(3)]
pre = {}
for (p, d, k), (cg, qg) in splits(idx, 3).items():
    key = f'{p}|{d}|{k}'
    G = {g: rz(sum(rz(H[f'{h}|1500|{key}'].astype(np.float64)) for h in hs) / len(hs)).astype(np.float32) for g, hs in GROUPS.items()}
    pre[p, d, k] = (B16[key].astype(np.float64), O[key].astype(np.float32), rz(kg_scores(F, keys, col, cg, qg, 0.01)).astype(np.float32), G)
print('成分算好了', flush=True)


def qs(cfg):
    """回傳 {(池, 抽樣, k): 每題 qscore}。"""
    out = {}
    for u, (B, Ou, Z, G) in pre.items():
        S = cfg['B'] * B + cfg['o'] * Ou
        for g in GROUPS:
            if cfg[g]:
                S = S + cfg[g] * G[g]
        out[u] = qscore(rz(S) + cfg['z'] * Z)
    return out


ref_q = qs(V19)
ref = {u: v.mean() for u, v in ref_q.items()}
print(f'第十九版重現：{np.mean(list(ref.values())):.4f}', flush=True)


def summary(name, r):
    du = np.array([np.mean([r[p, d, k] - ref[p, d, k] for k in KS]) for p, d in units])
    dk = [np.mean([r[p, d, k] - ref[p, d, k] for p, d in units]) for k in KS]
    return f'{name}: 分數 {np.mean(list(r.values())):.4f} 差 {du.mean():+.4f}（6 單位標準誤 {du.std(ddof=1) / np.sqrt(6):.4f}，{int((du > 0).sum())}／6；public {du[:3].mean():+.4f}、private {du[3:].mean():+.4f}；每題 1／2／3／5 盤 ' + '／'.join(f'{x:+.4f}' for x in dk) + '）'


def cand_t(cfg):
    """以候選為單位的成對差（每位候選 12 題先平均，兩池合併 1,200 位）。"""
    q = qs(cfg)
    diff = {p: np.zeros(600) for p in ['public', 'private']}
    for (p, d, k), v in q.items():
        diff[p] += (v - ref_q[p, d, k]) / 12
    x = np.concatenate([diff['public'], diff['private']])
    se = x.std(ddof=1) / np.sqrt(len(x))
    return f'以候選為單位：public {diff["public"].mean():+.5f}、private {diff["private"].mean():+.5f}，合併 {x.mean():+.5f}，標準誤 {se:.5f}，t = {x.mean() / se:.2f}'


grid = []
C4 = dict(V19, B=1.0, E17=12.0, sg=5.0, C6=0.0, 短段=1.5, KG=8.0, PB=40.0, AD=12.0, o=8.0, z=0.625)  # 第四輪最好＝第二十版
if len(sys.argv) > 1 and sys.argv[1] == 'pubest':  # 第二十版對第十九版：每池每題 1／2／3／5 盤的差，乘候選盤數比值換算新題與 Public（同 v19_public_est.py）
    RATIO = {1: 1.020, 2: 1.042, 3: 1.085, 5: 1.206}
    r20 = {u: v.mean() for u, v in qs(C4).items()}
    for pool in ['public', 'private']:
        dk = {k: np.mean([r20[p, d, kk] - ref[p, d, kk] for p, d, kk in r20 if p == pool and kk == k]) for k in KS}
        new = np.mean([dk[k] * RATIO[k] for k in KS])
        print(f'{pool}：每題 1／2／3／5 盤差 ' + '／'.join(f'{dk[k]:+.4f}' for k in KS) + f'；乘比值後新題 {new:+.4f}，Public 約 {new / 2:+.4f}', flush=True)
    for nm, r in [('第十九版', ref), ('第二十版', r20)]:
        pk = {k: np.mean([v for (p, d, kk), v in r.items() if kk == k]) for k in KS}
        print(f'{nm}：全部 {np.mean(list(r.values())):.4f}；每題 1／2／3／5 盤 ' + '／'.join(f'{pk[k]:.4f}' for k in KS), flush=True)
    print(name_c4 := '第二十版 ' + cand_t(C4), flush=True)
    sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == 'line':  # 第四輪最好的設定為中心，一次只動一個參數（乘 0.5～2 倍），看分數曲面的形狀
    print(f'== 單參數掃描（中心：第四輪最好的設定）', flush=True)
    for g in ['B', 'E17', 'sg', '短段', 'KG', 'PB', 'AD', 'o', 'z']:
        for m in [0.5, 0.75, 1.25, 1.5, 2.0]:
            print(summary(f'{g} ×{m:g}（{C4[g] * m:g}）', {u: v.mean() for u, v in qs(dict(C4, **{g: C4[g] * m})).items()}), flush=True)
    for c6 in [1.0, 2.0, 4.0]:
        print(summary(f'C6 {c6:g}', {u: v.mean() for u, v in qs(dict(C4, C6=c6)).items()}), flush=True)
    print(summary('中心', {u: v.mean() for u, v in qs(C4).items()}), flush=True)
    sys.exit()
elif len(sys.argv) > 1 and sys.argv[1] == '4':  # 第四輪：B16 固定 1，直接搜尋各組相對於 B16 的權重（總分整體標準化，B 降低＝其他一起放大）；sg 5、短段 1.5 固定
    for e17, c6, kg, pb, ad, o, z in itertools.product([8, 10, 12], [0, 1.5], [8, 10], [28, 32, 36, 40], [8, 10, 12], [7, 8, 9], [0.5, 0.625, 0.75]):
        grid.append(dict(V19, B=1.0, E17=float(e17), sg=5.0, C6=float(c6), 短段=1.5, KG=float(kg), PB=float(pb), AD=float(ad), o=float(o), z=z))
    print(f'== 第四輪權重格點 {len(grid)} 個設定（B16 固定 1、sg 5、短段 1.5）', flush=True)
elif len(sys.argv) > 1 and sys.argv[1] == '3':  # 第三輪：第二輪的 z、PB、KG 又落在邊緣，再往外擴；AD、開局習慣也放寬
    for e17, c6, sh, b, z, kg, pb, ad, o in itertools.product([6, 7], [0, 1], [1, 2], [0.625, 0.75], [0.5, 0.625, 0.75], [6, 8], [20, 24, 28], [4, 5, 6], [4, 5]):
        grid.append(dict(V19, E17=float(e17), sg=3.0, C6=float(c6), 短段=float(sh), B=b, z=z, KG=float(kg), PB=float(pb), AD=float(ad), o=float(o)))
    print(f'== 第三輪權重格點 {len(grid)} 個設定（sg 固定 3）', flush=True)
elif len(sys.argv) > 1 and sys.argv[1] == '2':  # 第二輪：第一輪最好的幾個參數落在格點邊緣，往外擴，並一起調 KataGo 三組與開局習慣
    for e17, sg, c6, sh, b, z, kg, pb, o in itertools.product([5, 6, 7], [2, 3], [0, 1], [1, 2], [0.5, 0.625, 0.75], [0.75, 1.0], [8, 10], [16, 20], [5, 6]):
        grid.append(dict(V19, E17=float(e17), sg=float(sg), C6=float(c6), 短段=float(sh), B=b, z=z, KG=float(kg), PB=float(pb), o=float(o)))
    print(f'== 第二輪權重格點 {len(grid)} 個設定（另加 KG、PB、開局習慣；AD 維持 5）', flush=True)
else:
    for e17, sg, c6, sh, b, z in itertools.product([2, 3, 4, 5], [1, 2, 3], [0, 1, 2, 3], [1, 2, 3], [0.75, 1.0, 1.25], [1.0, 1.25, 1.5]):
        grid.append(dict(V19, E17=float(e17), sg=float(sg), C6=float(c6), 短段=float(sh), B=b, z=z))
    print(f'== 權重格點 {len(grid)} 個設定（E17、sg、C6、短段、B16 比重、Z 權重；KataGo 三組與開局習慣維持第十九版）', flush=True)
res = []
for cfg in grid:
    r = {u: v.mean() for u, v in qs(cfg).items()}
    res.append((cfg, r, {pool: np.mean([r[p, d, k] - ref[p, d, k] for p, d in units if p == pool for k in KS]) for pool in ['public', 'private']}))
name = lambda c: '、'.join(f'{g} {c[g]:g}' for g in ['E17', 'sg', 'C6', '短段', 'B', 'z', 'KG', 'PB', 'AD', 'o'])
for pick, other in [('public', 'private'), ('private', 'public')]:
    best = max(res, key=lambda t: t[2][pick])
    print(f'在 {pick} 挑：{name(best[0])}，{pick} {best[2][pick]:+.4f}，{other}（沒參與挑選）{best[2][other]:+.4f}', flush=True)
order = sorted(res, key=lambda t: (t[2]['public'] + t[2]['private']) / 2, reverse=True)
for cfg, r, _ in order[:12]:
    print(summary(name(cfg), r), flush=True)
for cfg, r, _ in order[:3]:
    print(name(cfg), cand_t(cfg), flush=True)
