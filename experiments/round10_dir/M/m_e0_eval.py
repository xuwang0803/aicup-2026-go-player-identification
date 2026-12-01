"""第十輪主對話：E0（只對題目裡的一般棋題目盤扣執色概似比）疊在鎖版 O1 γ12 上，和 O1 γ12 逐題配對比（G0 重現、G1 挑版、G2 驗收）。
寫法：L 尺度（L＝S／(0.7·T_k)，各路自己的正式三位小數 T_k）扣 β·E0；結構照 experiments/round10_dir/S/s_color_on_O1.py，
E0 只數題目盤 hd＝0 的盤。RS/rs_verify_s1.py 是在 S 尺度扣 β·0.7·T_k·E0，兩種寫法在開發種子 2024 互相核對（G0）。
--check 1 另算第二十八版 b（不加 O1 的 Δ），核對 O1 γ12 − 第二十八版 b 和 runs/round9_1122/meta_fp/ga_O1g12_tkfix.txt 同種子相同。
事先登記見實驗紀錄.md「E0 事先登記」。只讀分數檔、只印統計量；每種子結果另存 --out 同名 .json，給 m_e0_agg.py 合計。
用法：python -I -X utf8 m_e0_eval.py --seeds 2024 --betas 1,2 --check 1 --out 檔.txt
      python -I -X utf8 m_e0_eval.py --seeds 1001,1002 --betas 1,2 --out 檔.txt
      python -I -X utf8 m_e0_eval.py --accept 1 --part 1 --betas 1,2 --out 檔.txt（驗收：每段 2 個種子、每段只准跑一次）"""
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
import numpy as np
import pandas as pd

import jlib as J

DEV = [777, 99, 4242, 2024, 31337, 8888]
SEL = [1001, 1002, 1003, 1004, 1005, 1006]
ACC = {1: [21251, 21252], 2: [21253, 21254], 3: [21255, 21256]}
MD = 'runs/round10_1123/dir/M/'
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='')
ap.add_argument('--betas', default='1,2')
ap.add_argument('--check', type=int, default=0)
ap.add_argument('--accept', type=int, default=0)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
T0 = time.time()
BETAS = [float(x) for x in a.betas.split(',')]
if a.accept:
    assert a.part in ACC and not a.seeds, '驗收只用 --part 1／2／3 指定種子'
    SD = ACC[a.part]
    mark = MD + f'accept_started_part{a.part}.txt'
    assert not os.path.exists(mark), f'驗收種子只准跑一次，{mark} 已經存在'
    with open(mark, 'w', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + f' 開始跑驗收第 {a.part} 段 {SD}；β {BETAS}\n')
else:
    SD = [int(x) for x in a.seeds.split(',')]
    assert SD and all(s in DEV + SEL for s in SD), f'只准開發種子 {DEV} 與挑版種子 {SEL}'
TKB = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.127}
TKN = {1: 0.196, 2: 0.140, 3: 0.123, 5: 0.127}
ALPHA, W = 0.730, 0.5
KS = J.KS

# ---- 執色：登錄盤與題目盤照 selftest_v6add.py 的 splits(idx, 3)（同 S/s_color_on_O1.py）----
idx = pd.read_csv('data/cache/tests_1111/index.csv')
isB = (idx.color.values == 'B').astype(np.float64)
even = (~(idx.hd.values > 0)).astype(np.float64)  # 一般棋（hd＝0）
EX = {}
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
print(f'執色項完成［{time.time() - T0:.0f} 秒］', flush=True)

N24 = 'runs/round6_1121/cline28/N24/'
with np.load(N24 + 'feat_N24.npz') as z:
    SSb = {(p, d, k): z[f'{p}|{d}|{k}|SS'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
with np.load(N24 + 'SSn_N24.npz') as z:
    SSn = {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}
with np.load('runs/round10_1123/dir/S/delta_O1g12.npz') as z:
    DO = {(p, d, k): z[f'{p}|{d}|{k}'].astype(np.float64) for p in J.POOLS for d in J.DRAWS for k in KS}


def bp(Lm, kk):
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


def sm(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def mixq(Ln, Lb, kk, ans):
    return J.qsc(W * sm(ALPHA * bp(Ln, kk)) + (1 - W) * sm(ALPHA * bp(Lb, kk)), ans)


lines, rec = [], []
for sd in SD:
    names = (['v28b'] if a.check else []) + [f'b{b:g}' for b in BETAS]
    Q = {nm: [] for nm in ['O1g12'] + names}
    KK, PL = [], []
    for u, sets in J.qsets(sd, 8, "D'").items():
        for q in sets:
            kk = np.array([k for _, k in q])
            ans = np.array([c for c, _ in q])
            Tb = np.array([TKB[int(x)] for x in kk])[:, None] * 0.7
            Tn = np.array([TKN[int(x)] for x in kk])[:, None] * 0.7
            Db = np.stack([DO[u + (k,)][c] for c, k in q])
            Lb0 = np.stack([SSb[u + (k,)][c] for c, k in q]) / Tb
            Ln0 = np.stack([SSn[u + (k,)][c] for c, k in q]) / Tn
            Lb, Ln = Lb0 + Db / Tb, Ln0 + Db / Tn
            E0 = np.stack([EX[u + (k,)][2][c] * EX[u + (k,)][0] + EX[u + (k,)][3][c] * EX[u + (k,)][1] for c, k in q])
            Q['O1g12'].append(mixq(Ln, Lb, kk, ans))
            if a.check:
                Q['v28b'].append(mixq(Ln0, Lb0, kk, ans))
            for b in BETAS:
                Q[f'b{b:g}'].append(mixq(Ln - b * E0, Lb - b * E0, kk, ans))
            KK.append(kk)
            PL.append(np.full(len(kk), J.POOLS.index(u[0])))
    KK, PL = np.concatenate(KK), np.concatenate(PL)
    q0 = np.concatenate(Q['O1g12'])
    r = {'seed': sd, 'base': float(q0.mean()), 'n': int(len(q0))}
    lines.append(f'種子 {sd}：O1 γ12 混合擬真 {q0.mean():.5f}（題數 {len(q0)}）［{time.time() - T0:.0f} 秒］')
    if a.check:
        d = q0 - np.concatenate(Q['v28b'])
        r['o1_minus_v28b'] = float(d.mean())
        lines.append(f'  核對：O1 γ12 − 第二十八版 b 配對 {d.mean():+.5f}（public {d[PL == 0].mean():+.5f}、private {d[PL == 1].mean():+.5f}）')
    for b in BETAS:
        d = np.concatenate(Q[f'b{b:g}']) - q0
        r[f'b{b:g}'] = {'mean': float(d.mean()), 'public': float(d[PL == 0].mean()), 'private': float(d[PL == 1].mean()),
                        'k': [float(d[KK == k].mean()) for k in KS], 'changed': int((d != 0).sum())}
        lines.append(f'  E0 β{b:g} − O1γ12：配對差 {d.mean():+.5f}（public {d[PL == 0].mean():+.5f}、private {d[PL == 1].mean():+.5f}；k=1／2／3／5 '
                     + '／'.join(f'{d[KK == k].mean():+.4f}' for k in KS) + f'；改變的題 {int((d != 0).sum())}）')
    rec.append(r)
    print('\n'.join(lines[-(1 + len(BETAS) + (1 if a.check else 0)):]), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'accept': a.accept, 'part': a.part, 'betas': BETAS, 'seeds': rec}, f, ensure_ascii=False, indent=1)
print(f'完成［{time.time() - T0:.0f} 秒］')
