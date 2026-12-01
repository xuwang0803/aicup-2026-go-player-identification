"""第十一輪 K 線：在 CPU 上照 Codex audit_hybrid_ceiling.py／score_hybrid_style.component 的寫法，重算三個成分在真實題目的分數矩陣（兩池），
題目與候選順序照我們正式檔的 dump（runs/round10_1123/dir/M/real/b2/zero_b2.csv.npz；先核對和 rr_b2、O1 γ12 兩份 dump 的 q／c／k 相同）。
輸出 runs/round11_1124/K/real/C_<成分>.npz（鍵 {pool}_C（400×600，已列 z 分數）、{pool}_q、{pool}_c、{pool}_k），給之後做正式檔用。
核對（都不用答案，真實題目也沒有答案）：
  R1 擬真矩陣重算：用 hybrid_candidate_embeddings.npz 照 splits 重算兩個鍵，和 Codex 存的 hybrid_simulation_matrices.npz 比最大差。
  R2 正式混合重現：E0 β2 兩份 dump 的 X 照 cline28_mix.py 混合取前五名，要和 sub_b2_mix.csv 新題 800 列逐列相同；O1 γ12 同理。
  R3 和 Codex 的 ceiling_audit.json 比：O1 γ12 混合後的對數機率 + 0.12·C 的第一名改變題數、前五名改變題數、label-free 上下限。
  R4 在 E0 β2 上加 w·C（post 接法）的第一名、前五名改變題數。
只讀 Codex 的檔（embedding 與 heldout，先複製到 runs/round11_1124/K/codex_inputs/<資料夾>/），只印統計量。
用法：python -I -B -X utf8 k_real_comp.py"""
import ctypes

_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k.SetPriorityClass(_k.GetCurrentProcess(), 0x40)  # IDLE
import os

for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = '1'
import json
import sys
import time

sys.path.insert(0, 'src')
import numpy as np
import pandas as pd

import plda

T0 = time.time()
CIN = 'runs/round11_1124/K/codex_inputs/'
OUT = 'runs/round11_1124/K/real/'
os.makedirs(OUT, exist_ok=True)
COMP = {'HYB': 'hybrid_style_24102_expanded_t8'}
POOLS, KS = ['public', 'private'], [1, 2, 3, 5]
ALPHA = 0.73
POINTS = np.exp(-np.arange(5))


def rz(S):  # 同 runs/levers_night_1117/local/vlib.py 的 rz（Codex 的 fusion.rz）
    S = np.asarray(S, dtype=np.float64)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def fit_mix(Xp, pidp, colp, Xt, pidt, colt, alpha, w):  # 逐字複製自 experiments/kgx_B_plda_tr.py 第 27～42 行
    mu = {c: Xp[colp == c].mean(0) for c in 'BW'}
    mut = {c: Xt[colt == c].mean(0) for c in 'BW'}
    Xpc = Xp - np.where((colp == 'B')[:, None], mu['B'][None, :], mu['W'][None, :])
    Xtc = Xt - np.where((colt == 'B')[:, None], mut['B'][None, :], mut['W'][None, :])
    mix = lambda a, b: (a + w * b) / (1 + w)
    W1 = plda.whitener(mix(plda.within(Xpc, pidp)[0], plda.within(Xtc, pidt)[0]), alpha)
    Zp = plda.unit(Xpc @ W1) * np.sqrt(Xp.shape[1])
    Zt = plda.unit(Xtc @ W1) * np.sqrt(Xp.shape[1])
    Swp, Sbp = plda.within(Zp, pidp)
    Swt, Sbt = plda.within(Zt, pidt)
    W2 = plda.whitener(mix(Swp, Swt), alpha)
    B = W2 @ mix(Sbp, Sbt) @ W2
    ev, V = np.linalg.eigh((B + B.T) / 2)
    return dict(mu_B=mu['B'], mu_W=mu['W'], W1=W1, T=W2 @ V, lam=np.maximum(ev, 1e-6))


def predictive_scores(embeddings, enroll, query, between_variance):  # 同 Codex evaluate_move_style.py 第 24～33 行
    candidate_means = embeddings[np.asarray(enroll)].mean(axis=1)
    query_means = embeddings[np.asarray(query)].mean(axis=1)
    enrolled_count, query_count = len(enroll[0]), len(query[0])
    shrinkage = between_variance / (between_variance + 1 / enrolled_count)
    variance = 1 / query_count + between_variance * (1 - shrinkage)
    candidate_scaled = candidate_means * shrinkage / np.sqrt(variance)
    query_scaled = query_means / np.sqrt(variance)
    return query_scaled @ candidate_scaled.T - (candidate_scaled ** 2).sum(axis=1) / 2


def component(features, keys, colors, registration, questions, reference, ref_player, ref_color):  # 同 Codex score_hybrid_style.py 第 20～37 行
    enroll = np.concatenate(registration)
    query = np.concatenate(questions)
    union = np.concatenate((enroll, query))
    assert np.unique(union).size == len(union)
    center = features[enroll].mean(0)
    scale = features[enroll].std(0) + 1e-9
    x, xt = (features[union] - center) / scale, (reference - center) / scale
    lookup = np.full(len(features), -1)
    lookup[union] = np.arange(len(union))
    cg, qg = [lookup[rows] for rows in registration], [lookup[rows] for rows in questions]
    estimates = []
    for weight in (3.0, 10.0):
        fit = fit_mix(x[:len(enroll)], keys[enroll], colors[enroll], xt, ref_player, ref_color, 0.3, weight)
        transformed = plda.transform(x, colors[union], fit)
        estimates.append(rz(predictive_scores(transformed, cg, qg, fit["lam"])))
    return rz(np.mean(estimates, axis=0))


def component_cached(features, keys, colors, registration, questions, reference, ref_player, ref_color, cache):
    """同 component，但同一池的 PLDA 擬合（只依登錄盤與參考盤，和題目盤無關）各 k 共用，省掉重複擬合；數值和逐 k 重擬相同。"""
    enroll = np.concatenate(registration)
    query = np.concatenate(questions)
    union = np.concatenate((enroll, query))
    assert np.unique(union).size == len(union)
    if 'fits' not in cache:
        center = features[enroll].mean(0)
        scale = features[enroll].std(0) + 1e-9
        xe, xt = (features[enroll] - center) / scale, (reference - center) / scale
        cache.update(center=center, scale=scale, enroll=enroll,
                     fits=[fit_mix(xe, keys[enroll], colors[enroll], xt, ref_player, ref_color, 0.3, w) for w in (3.0, 10.0)])
    assert np.array_equal(cache['enroll'], enroll)
    x = (features[union] - cache['center']) / cache['scale']
    lookup = np.full(len(features), -1)
    lookup[union] = np.arange(len(union))
    cg, qg = [lookup[rows] for rows in registration], [lookup[rows] for rows in questions]
    estimates = [rz(predictive_scores(plda.transform(x, colors[union], fit), cg, qg, fit["lam"])) for fit in cache['fits']]
    return rz(np.mean(estimates, axis=0))


def lsm(Z):
    m = Z.max(1, keepdims=True)
    return Z - m - np.log(np.exp(Z - m).sum(1, keepdims=True))


def sm(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


index = pd.read_csv('data/cache/tests_1111/index.csv')
labels, colors = index.key.to_numpy(dtype=str), index.color.to_numpy(dtype=str)
D = {}
for tag, path in (('b2', 'runs/round10_1123/dir/M/real/b2/'), ('O1', 'runs/round9_1122/meta_fp/real/O1g12/')):
    nm = 'b2' if tag == 'b2' else 'O1g12'
    with np.load(path + f'zero_{nm}.csv.npz', allow_pickle=True) as z, np.load(path + f'rr_{nm}.csv.npz', allow_pickle=True) as r:
        D[tag] = {f'{p}_{x}': (z[f'{p}_{x}'], r[f'{p}_{x}']) for p in POOLS for x in 'Xqck'}
lines = []
for p in POOLS:
    for x in 'qck':
        ref = D['b2'][f'{p}_{x}'][0]
        assert all(np.array_equal(ref, D[t][f'{p}_{x}'][j]) for t in D for j in (0, 1)), f'{p}_{x} 順序不同'
    lines.append(f'{p}：E0 β2 與 O1 γ12 的 zero／rr 四份 dump 的題目、候選、盤數順序相同；題數 {len(D["b2"][p + "_q"][0])}、候選 {len(D["b2"][p + "_c"][0])}、'
                 f'k=1／2／3／5 題數 ' + '／'.join(str(int((D['b2'][p + '_k'][0] == k).sum())) for k in KS))

# R2：正式混合重現（cline28_mix.py：P＝0.5·sm(α·X_rr)＋0.5·sm(α·X_zero)，stable argsort 取前五名）
MIXLOG, TOP = {}, {}
for tag, csv in (('b2', 'runs/round10_1123/dir/M/real/b2/sub_b2_mix.csv'), ('O1', 'runs/round9_1122/meta_fp/real/O1g12/sub_O1g12_mix.csv')):
    sub = pd.read_csv(csv).set_index('question_id')
    for p in POOLS:
        Xz, Xr = D[tag][f'{p}_X']
        q, c = D[tag][f'{p}_q'][0], D[tag][f'{p}_c'][0]
        P = 0.5 * sm(ALPHA * Xr) + 0.5 * sm(ALPHA * Xz)
        t5 = np.argsort(-P, axis=1, kind='stable')[:, :5]
        same = all(list(c[t5[i]]) == list(sub.loc[q[i]].values) for i in range(len(q)))
        G = np.logaddexp(lsm(ALPHA * Xz), lsm(ALPHA * Xr)) - np.log(2)
        tg = np.argsort(-G, axis=1, kind='stable')[:, :5]
        MIXLOG[tag, p], TOP[tag, p] = G, t5
        lines.append(f'R2 {tag} {p}：機率混合前五名和 {os.path.basename(csv)} 新題逐列相同 {same}；對數混合（Codex 寫法）前五名和機率混合不同 {int((tg != t5).any(1).sum())} 題')
print('\n'.join(lines), flush=True)


def changes(old, G, add, n):
    new = np.argsort(-(G + add), axis=1, kind='stable')[:, :5]
    rows = np.arange(len(old))[:, None]
    val = np.zeros((len(old), n))
    val[rows, new] = POINTS
    val[rows, old] -= POINTS
    return int((old[:, 0] != new[:, 0]).sum()), int((old != new).any(1).sum()), float(val.max(1).sum() / 800), float(val.min(1).sum() / 800), new


report = {}
for cname, folder in COMP.items():
    t1 = time.time()
    src = CIN + folder + '/'  # Codex 檔的複本（SHA-256 見 codex_inputs/sha256_inputs.txt）
    with np.load(src + 'hybrid_all_embeddings.npz') as e, np.load(src + 'hybrid_heldout.npz') as h, \
            np.load(src + 'hybrid_candidate_embeddings.npz') as ce:
        feature = e['F'].astype(float)
        assert np.array_equal(e['rows'], np.arange(len(index)))
        cand_rows = np.flatnonzero(index.kind.eq('cand'))
        assert np.array_equal(ce['rows'], cand_rows)
        cand_f = ce['F'].astype(float)
        same_cand = float(np.abs(cand_f - feature[cand_rows]).max())
        ref_f, ref_p, ref_c = h['F'].astype(float), h['player'], h['color']
        ref_rows = h['rows'] if 'rows' in h.files else None
    out = [f'{cname}（{folder}）：全部 {len(feature)} 盤 × {feature.shape[1]} 維；候選盤向量和 all 檔的最大差 {same_cand:.1e}；參考盤 {len(ref_f)} 盤、{len(np.unique(ref_p))} 人'
           + (f'（官方訓練集 index 列號範圍 {int(ref_rows.min())}～{int(ref_rows.max())}）' if ref_rows is not None else '')]
    # R1：擬真矩陣重算兩個鍵（public|0|1、private|2|5），和 Codex 存的比
    feat_sim = np.zeros_like(feature)  # 同 Codex prepare_matrices：只放候選盤（candidate 檔）
    feat_sim[cand_rows] = cand_f
    with np.load(CIN + folder + '/hybrid_simulation_matrices.npz') as z:
        for p, d, k in (('public', 0, 1), ('private', 2, 5)):
            cand = index[(index.pool == p) & (index.kind == 'cand')]
            prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow]
            cg = [prow[i][perms[i][k:]] for i in range(600)]
            qg = [prow[i][perms[i][:k]] for i in range(600)]
            M = component(feat_sim, labels, colors, cg, qg, ref_f, ref_p, ref_c)
            out.append(f'  R1 擬真 {p}|{d}|{k} 重算和 Codex 存檔最大差 {float(np.abs(M - z[f"{p}|{d}|{k}"]).max()):.1e}')
    save, rep = {}, {}
    for p in POOLS:
        q, c, kk = D['b2'][f'{p}_q'][0], D['b2'][f'{p}_c'][0], D['b2'][f'{p}_k'][0]
        registered = [np.flatnonzero(labels == player) for player in c]
        assert all(len(r) == 10 for r in registered)
        C = np.zeros((len(q), len(c)))
        cache = {}
        for k in KS:
            part = np.flatnonzero(kk == k)
            inquiry = [np.flatnonzero(labels == q[row]) for row in part]
            assert all(len(r) == k for r in inquiry)
            C[part] = component_cached(feature, labels, colors, registered, inquiry, ref_f, ref_p, ref_c, cache)
        save[f'{p}_C'], save[f'{p}_q'], save[f'{p}_c'], save[f'{p}_k'] = C, q, c, kk
        o1 = changes(TOP['O1', p], MIXLOG['O1', p], 0.12 * C, len(c))
        rep[p] = {'O1_w0.12': o1[:4]}
        out.append(f'  R3 {p} O1 γ12＋0.12·C：第一名改變 {o1[0]}、前五名改變 {o1[1]}、上限 {o1[2]:+.6f}、下限 {o1[3]:+.6f}')
        for w in (0.06, 0.12, 0.2):
            r4 = changes(TOP['b2', p], MIXLOG['b2', p], w * C, len(c))
            rep[p][f'E0b2_w{w:g}'] = r4[:4]
            out.append(f'  R4 {p} E0 β2＋{w:g}·C：第一名改變 {r4[0]}、前五名改變 {r4[1]}、上限 {r4[2]:+.6f}、下限 {r4[3]:+.6f}')
    with open(CIN + folder + '/ceiling_audit.json', encoding='utf-8') as f:
        cx = json.load(f)['label_free_bounds']
    for p in POOLS:
        mine = rep[p]['O1_w0.12']
        ok = (mine[0] == cx[p]['top1_changed'] and mine[1] == cx[p]['top5_changed']
              and abs(mine[2] - cx[p]['max_possible_increase']) < 1e-9 and abs(mine[3] - cx[p]['max_possible_decrease']) < 1e-9)
        out.append(f'  R3 {p} 和 Codex ceiling_audit.json（第一名 {cx[p]["top1_changed"]}、前五名 {cx[p]["top5_changed"]}、上限 {cx[p]["max_possible_increase"]:+.6f}）一致：{ok}')
    np.savez(OUT + f'C_{cname}.npz', **save)
    report[cname] = rep
    out.append(f'  存 {OUT}C_{cname}.npz［{time.time() - t1:.0f} 秒］')
    print('\n'.join(out), flush=True)
    lines += out
with open(OUT + 'k_real_comp.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
with open(OUT + 'k_real_comp.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print(f'完成［{time.time() - T0:.0f} 秒］')
