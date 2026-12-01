"""把鎖版 O1 γ12（只加 k=1）對 N24 基準總分的改變量 Δ 存下來，給 s_color_on_O1.py 疊加用。
寫法逐行照 experiments/round9/meta_fp_cline28.py（pb_group、lm_group_list、NG、INNER、fuse；member 用 runs/round9_1122/meta_fp/mfpO1.npz:mfpO1），
並照它的核對：重算的基準 SS 和 cline28 特徵檔最大差 < 1e-5。只讀既有檔案；輸出 runs/round10_1123/dir/S/delta_O1g12.npz。"""
import ctypes

_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k.SetPriorityClass(_k.GetCurrentProcess(), 0x40)
import os

for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = '1'
import sys
import time

R3 = 'runs/levers_night_1117/'
sys.path.insert(0, R3 + 'local')
sys.path.insert(0, R3 + 'joint')
import numpy as np

import jlib as J
import vlib as C

T0 = time.time()
N24 = 'runs/round6_1121/cline28/N24/'
KW = {1: 1.0, 2: 0.0, 3: 0.0, 5: 0.0}
G = 12.0
L5 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11'), ('8', 'b8'), ('14', 'b14')]
K3 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11')]


def load_member(path, nm):
    with np.load(path) as z:
        m = {key: np.asarray(z[f'{nm}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
    assert all(v.shape == (600, 600) and np.isfinite(v).all() for v in m.values())
    return m


def pb_group():
    mem = [(f'tta_full/kgx_B_pldatr_T8_{Ly}_w{w}.npz', f'kgTST8{x}w{w}') for w in [3, 10] for x, Ly in L5]
    mem += [(f'kgx_B_pldatr_s1_r5k_{Ly}_w{w}.npz', f'kgTSK{x}w{w}') for w in [3, 10] for x, Ly in K3]
    acc = {key: 0.0 for key in C.KEYS}
    for f, nm in mem:
        with np.load(C.R + f) as z:
            for key in C.KEYS:
                acc[key] = acc[key] + C.rz(z[f'{nm}|1500|{C.ks(key)}'])
    return {key: C.rz(acc[key] / len(mem)) for key in C.KEYS}


def lm_group_list(path):
    items = [s.strip() for s in open(path, encoding='utf-8').read().split() if s.strip()]
    members = []
    for it in items:
        p, nm = it.rsplit(':', 1)
        members.append((p if (p[:2].upper() == 'C:' or p.startswith(C.R)) else C.R + p, nm))
    acc = {key: 0.0 for key in C.KEYS}
    for p, nm in members:
        m = load_member(p, nm)
        for key in C.KEYS:
            acc[key] = acc[key] + C.rz(m[key])
    return {key: C.rz(acc[key] / len(members)).astype(np.float32).astype(np.float64) for key in C.KEYS}, len(members)


pre, _, _, Z = C.load_base()
PB = pb_group()
LM, nlm = lm_group_list(N24 + 'lmset_N24.txt')
H = {}
for f in ['nb/NT8_public.npz', 'nb/NT8_private.npz']:
    with np.load(R3 + 'local/' + f) as z:
        H.update({k: z[k] for k in z.files if k.split('|')[0] in {'NT8LN5', 'NT8LN20'}})
NG = {key: C.rz((C.rz(H[f'NT8LN5|1500|{C.ks(key)}']) + C.rz(H[f'NT8LN20|1500|{C.ks(key)}'])) / 2) for key in C.KEYS}
INNER = {key: pre[key] + C.W_PB * PB[key] + C.W_LM * LM[key] + 2.0 * NG[key] for key in C.KEYS}
del pre, PB, LM, NG, H


def fuse(g=0.0, X=None):
    return {key: C.rz(INNER[key] + (g * KW[key[2]] * X[key] if X is not None and KW[key[2]] else 0.0)) + C.Z_W * Z[key] for key in C.KEYS}


SSr = fuse()
with np.load(N24 + 'feat_N24.npz') as z:
    SSb = {key: z[f'{C.ks(key)}|SS'].astype(np.float64) for key in C.KEYS}
dmax = max(np.abs(SSr[key] - SSb[key]).max() for key in C.KEYS)
print(f'LM 組 {nlm} 個成員；重算的基準 SS 和 cline28 特徵檔最大差 {dmax:.2e}［{time.time() - T0:.0f} 秒］', flush=True)
assert dmax < 1e-5
m = load_member('runs/round9_1122/meta_fp/mfpO1.npz', 'mfpO1')
X = {key: C.rz(C.rz(m[key]) / 1) for key in C.KEYS}
SSg = fuse(G, X)
D = {C.ks(key): (SSg[key] - SSr[key]) for key in C.KEYS}
print('Δ 最大絕對值（k=1／2／3／5）：' + '／'.join(f'{max(np.abs(D[C.ks(key)]).max() for key in C.KEYS if key[2] == k):.4f}' for k in J.KS), flush=True)
np.savez('runs/round10_1123/dir/S/delta_O1g12.npz', **D)
print(f'完成［{time.time() - T0:.0f} 秒］')
