"""第十一輪（主對話）HYB 挑版與驗收：在 b05（E0 β2＋HD−0.5）上，把 Codex expanded_hybrid t8 的成分 C_HYB 以 w·C 加在
兩路各半混合後的對數機率上（Codex 的原寫法，K 線 k_codex_eval.py 的 post 接法），和 b05 逐題配對比。
C_HYB：runs/round11_1124/K/codex_inputs/hybrid_style_24102_expanded_t8/hybrid_simulation_matrices.npz（Codex 已做列 z 分數）。
拆分、E0、O1、HD、T_k、α、w、BP 全照 experiments/round11/K/k_codex_eval.py（--hd -0.5 的 baseHD 與 HDpost）。
事先登記見實驗紀錄.md「HYB 事先登記」。只印統計量；每種子結果另存 --out 同名 .json。
用法：python -I -X utf8 r11_hyb_eval.py --seeds 1201 --out 檔.txt
      python -I -X utf8 r11_hyb_eval.py --accept 1 --part 1 --out 檔.txt（驗收：每段 2 個種子、每段只准跑一次）"""
import ctypes

_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k.SetPriorityClass(_k.GetCurrentProcess(), 0x40)  # IDLE
import os

for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = '1'
import argparse
import json
import sys
import time

sys.path.insert(0, 'runs/levers_night_1117/joint')
sys.path.insert(0, 'src')
import numpy as np
import pandas as pd

import jlib as J
from meta import beta_ll, hd_prior

DEV = [777, 99, 4242, 2024, 31337, 8888]
SEL = [1201, 1202, 1203, 1204, 1205, 1206]
ACC = {1: [21271, 21272], 2: [21273, 21274], 3: [21275, 21276]}
MD = 'runs/round11_1124/hyb/'
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='')
ap.add_argument('--accept', type=int, default=0)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
T0 = time.time()
os.makedirs(MD, exist_ok=True)
if a.accept:
    assert a.part in ACC and not a.seeds, '驗收只用 --part 1／2／3 指定種子'
    SD = ACC[a.part]
    mark = MD + f'accept_started_part{a.part}.txt'
    assert not os.path.exists(mark), f'驗收種子只准跑一次，{mark} 已經存在'
    with open(mark, 'w', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + f' 開始跑驗收第 {a.part} 段 {SD}\n')
else:
    SD = [int(x) for x in a.seeds.split(',')]
    assert SD and all(s in SEL + DEV for s in SD), f'只准挑版種子 {SEL} 與開發種子 {DEV}（開發種子只做重現核對）'
TKB = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.127}
TKN = {1: 0.196, 2: 0.140, 3: 0.123, 5: 0.127}
ALPHA, W, BE0, BHD, WH = 0.730, 0.5, 2.0, -0.5, 0.12
KS = J.KS

idx = pd.read_csv('data/cache/tests_1111/index.csv')
isB = (idx.color.values == 'B').astype(np.float64)
even = (~(idx.hd.values > 0)).astype(np.float64)
hdv = (idx.hd.values > 0).astype(int)
EX, AH = {}, {}
for p in J.POOLS:
    cand = idx[(idx.pool == p) & (idx.kind == 'cand')]
    prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
    assert len(prow) == 600 and all(len(r) == 10 for r in prow)
    for d in J.DRAWS:
        rng = np.random.default_rng(d)
        perms = [rng.permutation(10) for _ in prow]
        for k in KS:
            cg = [prow[i][perms[i][k:]] for i in range(600)]
            qg = [prow[i][perms[i][:k]] for i in range(600)]
            n = np.array([len(g) for g in cg], dtype=np.float64)
            B = np.array([isB[g].sum() for g in cg])
            mu = B.sum() / n.sum()
            vp = max(np.var(B / n) - mu * (1 - mu) * np.mean(1 / n), 1e-4)
            aa = mu * (1 - mu) / vp - 1
            ph = (B + aa * mu) / (n + aa)
            nb0 = np.array([(isB[g] * even[g]).sum() for g in qg])
            nw0 = np.array([((1 - isB[g]) * even[g]).sum() for g in qg])
            EX[p, d, k] = (np.log(ph / mu), np.log((1 - ph) / (1 - mu)), nb0, nw0)
            p0, tau = hd_prior(cg, hdv)
            xc = np.array([hdv[g].sum() for g in cg], float)
            AH[p, d, k] = np.stack([beta_ll(xc, n, hdv[g], p0, tau) for g in qg])

N24 = 'runs/round6_1121/cline28/N24/'
with np.load(N24 + 'feat_N24.npz') as z:
    SSb = {(p, d, k): z[f'{p}|{d}|{k}|SS'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
with np.load(N24 + 'SSn_N24.npz') as z:
    SSn = {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
with np.load('runs/round10_1123/dir/S/delta_O1g12.npz') as z:
    DO = {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
with np.load('runs/round11_1124/K/codex_inputs/hybrid_style_24102_expanded_t8/hybrid_simulation_matrices.npz') as z:
    CH = {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
print(f'讀檔完成［{time.time() - T0:.0f} 秒］', flush=True)


def bp(Lm, kk):
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


def lsm(Z):
    m = Z.max(1, keepdims=True)
    return Z - m - np.log(np.exp(Z - m).sum(1, keepdims=True))


def logmix(Ln, Lb, kk):
    return np.logaddexp(np.log(W) + lsm(ALPHA * bp(Ln, kk)), np.log(1 - W) + lsm(ALPHA * bp(Lb, kk)))


lines, rec = [], []
for sd in SD:
    Q = {'base': [], 'hyb': []}
    KK, PL = [], []
    for u, sets in J.qsets(sd, 8, "D'").items():
        for q in sets:
            kk = np.array([k for _, k in q])
            ans = np.array([c for c, _ in q])
            Tb = np.array([TKB[int(x)] for x in kk])[:, None] * 0.7
            Tn = np.array([TKN[int(x)] for x in kk])[:, None] * 0.7
            Db = np.stack([DO[u + (k,)][c] for c, k in q])
            Lb = np.stack([SSb[u + (k,)][c] for c, k in q]) / Tb + Db / Tb
            Ln = np.stack([SSn[u + (k,)][c] for c, k in q]) / Tn + Db / Tn
            E0 = np.stack([EX[u + (k,)][2][c] * EX[u + (k,)][0] + EX[u + (k,)][3][c] * EX[u + (k,)][1] for c, k in q])
            HD = np.stack([AH[u + (k,)][c] for c, k in q])
            Lb, Ln = Lb - BE0 * E0 - BHD * HD, Ln - BE0 * E0 - BHD * HD
            G = logmix(Ln, Lb, kk)
            C = np.stack([CH[u + (k,)][c] for c, k in q])
            Q['base'].append(J.qsc(G, ans))
            Q['hyb'].append(J.qsc(G + WH * C, ans))
            KK.append(kk)
            PL.append(np.full(len(kk), J.POOLS.index(u[0])))
    KK, PL = np.concatenate(KK), np.concatenate(PL)
    q0 = np.concatenate(Q['base'])
    d = np.concatenate(Q['hyb']) - q0
    r = {'seed': sd, 'base': float(q0.mean()), 'n': int(len(q0)),
         'HYB0.12': {'mean': float(d.mean()), 'public': float(d[PL == 0].mean()), 'private': float(d[PL == 1].mean()),
                     'k': [float(d[KK == k].mean()) for k in KS], 'changed': int((d != 0).sum())}}
    rec.append(r)
    lines.append(f'種子 {sd}：b05（E0 β2＋HD−0.5）擬真 {q0.mean():.5f}（題數 {len(q0)}）［{time.time() - T0:.0f} 秒］')
    lines.append(f'  HYB0.12 − b05：{d.mean():+.5f}（public {d[PL == 0].mean():+.5f}、private {d[PL == 1].mean():+.5f}；k=1／2／3／5 '
                 + '／'.join(f'{d[KK == k].mean():+.4f}' for k in KS) + f'；改變的題 {int((d != 0).sum())}）')
    print('\n'.join(lines[-2:]), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'accept': a.accept, 'part': a.part, 'seeds': rec}, f, ensure_ascii=False, indent=1)
print(f'完成［{time.time() - T0:.0f} 秒］')
