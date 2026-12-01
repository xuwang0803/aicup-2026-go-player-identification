"""第十一輪（主對話）開發種子初篩：在已上傳的 E0 β2（O1 γ12 上扣 2·E0）上，再扣 β·A，和 E0 β2 逐題配對比。
A 是棋局層級屬性的序列預測對數機率（統計量只用登錄盤 cg，題目盤 qg 只拿來打分）：
  LEN：log 總手數，常態－常態（同 experiments/excl/meta2.py 的 len_ll）。
  LAST：目標玩家下最後一手，Beta 先驗（同 meta2.py 的 last，src/meta.py 的 beta_ll、hd_prior）。
  HD：讓先，Beta 先驗（同 src/meta.py 的 hd_loglik）。
  E0x：E0 再多扣一倍（總共 β3），只當診斷。
β 正＝扣（模型多算了這個屬性），β 負＝加（模型少算）。拆分、E0、O1、T_k、α、w 全照 experiments/round10_dir/M/m_e0_eval.py。
另算 O1 γ12（不扣 E0）核對：E0 β2 − O1 γ12 要和第十輪同種子結果相同（2024 是 +0.00100）。
只准開發種子、只印統計量；每種子結果另存 --out 同名 .json。
用法：python -I -X utf8 r11_attr_eval.py --seeds 777 --out 檔.txt"""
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
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
SD = [int(x) for x in a.seeds.split(',')]
assert SD and all(s in DEV for s in SD), f'初篩只准開發種子 {DEV}'
T0 = time.time()
TKB = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.127}
TKN = {1: 0.196, 2: 0.140, 3: 0.123, 5: 0.127}
ALPHA, W, BE0 = 0.730, 0.5, 2.0
KS = J.KS
VARS = [('LEN', 1.0), ('LEN', 0.5), ('LEN', -0.5), ('LAST', 1.0), ('LAST', 0.5), ('LAST', -0.5),
        ('HD', 0.5), ('HD', -0.5), ('E0x', 1.0)]


def len_ll(x, cg, qg):
    """同 experiments/excl/meta2.py：θ_c ~ N(μ0, σb²)，每盤 x ~ N(θ_c, σw²)，題目各盤依序算預測對數機率。"""
    xs = [x[np.asarray(g)] for g in cg]
    n = np.array([len(v) for v in xs], float)
    m = np.array([v.mean() for v in xs])
    sw2 = sum(((v - v.mean()) ** 2).sum() for v in xs) / (n.sum() - len(xs))
    mu0 = np.concatenate(xs).mean()
    sb2 = max(m.var() - sw2 * np.mean(1 / n), 1e-4)
    out = []
    for g in qg:
        prec, num = n / sw2 + 1 / sb2, n * m / sw2 + mu0 / sb2
        ll = np.zeros(len(xs))
        for v in x[np.asarray(g)]:
            mean, var = num / prec, 1 / prec + sw2
            ll += -0.5 * (np.log(2 * np.pi * var) + (v - mean) ** 2 / var)
            prec, num = prec + 1 / sw2, num + v / sw2
        out.append(ll)
    return np.stack(out)


# ---- 屬性與拆分（拆分照 selftest_v6add.py 的 splits(idx, 3)，同 m_e0_eval.py）----
idx = pd.read_csv('data/cache/tests_1111/index.csv')
nm, off = idx.n_moves.to_numpy(), idx.offset.to_numpy()
moves = np.memmap('data/cache/tests_1111/moves.i16', np.int16, 'r', shape=(int(nm.sum()),))
last = ((moves[off + nm - 1] >= 361) == (idx.color.values == 'W')).astype(int)
xlen = np.log(nm.astype(np.float64))
hd = (idx.hd.values > 0).astype(int)
isB = (idx.color.values == 'B').astype(np.float64)
even = (~(idx.hd.values > 0)).astype(np.float64)
EX, AT, DIAG = {}, {}, []
for p in J.POOLS:
    cand = idx[(idx.pool == p) & (idx.kind == 'cand')]
    prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
    assert len(prow) == 600 and all(len(r) == 10 for r in prow)
    allc = np.concatenate(prow)
    DIAG.append(f'{p} 登錄盤：目標下最後一手比例 {last[allc].mean():.3f}、讓先比例 {hd[allc].mean():.3f}、log 手數平均 {xlen[allc].mean():.3f}')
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
            AT[p, d, k, 'LEN'] = len_ll(xlen, cg, qg)
            for nmz, v in (('LAST', last), ('HD', hd)):
                p0, tau = hd_prior(cg, v)
                xc = np.array([v[g].sum() for g in cg], float)
                AT[p, d, k, nmz] = np.stack([beta_ll(xc, n, v[g], p0, tau) for g in qg])
print('\n'.join(DIAG), flush=True)
print(f'屬性項完成［{time.time() - T0:.0f} 秒］', flush=True)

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
VN = [f'{v}{b:+g}' for v, b in VARS]
for sd in SD:
    Q = {nmz: [] for nmz in ['O1g12', 'base'] + VN}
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
            Lb, Ln = Lb - BE0 * E0, Ln - BE0 * E0
            Q['base'].append(mixq(Ln, Lb, kk, ans))
            for (v, b), vn in zip(VARS, VN):
                A = E0 if v == 'E0x' else np.stack([AT[u + (k, v)][c] for c, k in q])
                Q[vn].append(mixq(Ln - b * A, Lb - b * A, kk, ans))
            KK.append(kk)
            PL.append(np.full(len(kk), J.POOLS.index(u[0])))
    KK, PL = np.concatenate(KK), np.concatenate(PL)
    q0 = np.concatenate(Q['base'])
    dO = q0 - np.concatenate(Q['O1g12'])
    r = {'seed': sd, 'base': float(q0.mean()), 'n': int(len(q0)), 'e0b2_minus_o1': float(dO.mean())}
    lines.append(f'種子 {sd}：E0 β2 擬真 {q0.mean():.5f}（題數 {len(q0)}）；核對 E0 β2 − O1 γ12 {dO.mean():+.5f}［{time.time() - T0:.0f} 秒］')
    for vn in VN:
        d = np.concatenate(Q[vn]) - q0
        r[vn] = {'mean': float(d.mean()), 'public': float(d[PL == 0].mean()), 'private': float(d[PL == 1].mean()),
                 'k': [float(d[KK == k].mean()) for k in KS], 'changed': int((d != 0).sum())}
        lines.append(f'  {vn} − E0β2：{d.mean():+.5f}（public {d[PL == 0].mean():+.5f}、private {d[PL == 1].mean():+.5f}；k=1／2／3／5 '
                     + '／'.join(f'{d[KK == k].mean():+.4f}' for k in KS) + f'；改變的題 {int((d != 0).sum())}）')
    rec.append(r)
    print('\n'.join(lines[-(1 + len(VN)):]), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(DIAG + lines) + '\n')
    with open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'vars': VN, 'seeds': rec}, f, ensure_ascii=False, indent=1)
print(f'完成［{time.time() - T0:.0f} 秒］')
