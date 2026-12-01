"""（複製自 levers_night/comp/clib.py，只把成分資料夾改成本資料夾的 v26f/）comp 角度共用：讀成分、組第二十六版 f 的總分、不重排自我測驗、D' 擬真＋分群互斥。
組法和 experiments/excl/v24_add.py 相同：SS = rz(B16 + o*O + sum_g gamma_g * rz(mean_m rz(member_m))) + z*Z。
擬真流程和 runs/big_levers_1116/simlib.py 相同（gen、qsets、fit_tk 301 點、rerank_groups G235｜G13、T×0.5、λ0.75、1,000 次）。
只讀 . 的檔案，輸出都在本資料夾的 comp/ 底下。"""
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/excl')
import numpy as np
from excl_lib import rerank_groups

HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
CD = HERE + 'v26f/'
R = 'runs/'
V26D = 'runs/levers_night_1117/local/comp_v26d.npz'
POOLS, DRAWS, KS = ['public', 'private'], [0, 1, 2], [1, 2, 3, 5]
KEYS = [(p, d, k) for p in POOLS for d in DRAWS for k in KS]
UNITS = [(p, d) for p in POOLS for d in DRAWS]
# 第二十六版 f（runs/groups_v26f.txt、experiments/excl/stage_tta_r5k.sh 的 v26f 設定）
W_FIX = {'E17': 12.0, 'sg': 2.5, '短段': 1.5, 'KG': 4.0, 'AD': 12.0, 'JS': 2.5}
W_PB, W_LM, O_W, Z_W = 40.0, 75.0, 8.0, 0.3125
TK_V26F = {1: 0.196, 2: 0.137, 3: 0.119, 5: 0.123}
TGRID = np.exp(np.linspace(np.log(0.05), np.log(1.0), 301))
T0 = time.time()


def ks(key):
    return f'{key[0]}|{key[1]}|{key[2]}'


def rz(S):
    S = np.asarray(S, dtype=np.float64)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def load_comp(name):
    """comp/<name>.npz（鍵 p|d|k，float32）→ {key: float64 矩陣}。"""
    with np.load(CD + name + '.npz') as z:
        return {key: z[ks(key)].astype(np.float64) for key in KEYS}


def load_base():
    """pre（B16＋o·O＋固定組）、PB8、LM8、Z。"""
    return load_comp('pre_fix'), load_comp('PB8'), load_comp('LM8'), load_comp('Z')


def fuse(pre, PB, LM, Z, wpb=W_PB, wlm=W_LM, extra=None):
    """extra：[(γ, {key: 已 rz 的矩陣}), ...] 加在 rz 裡面。"""
    SS = {}
    for key in KEYS:
        s = pre[key] + wpb * PB[key] + wlm * LM[key]
        for g, X in (extra or []):
            s = s + g * X[key]
        SS[key] = rz(s) + Z_W * Z[key]
    return SS


def rank_of(M, ans):
    t = M[np.arange(len(M)), ans]
    return (M > t[:, None]).sum(1)


def qsc(r):
    return np.where(r < 5, np.exp(-np.asarray(r, dtype=np.float64)), 0.0)


def plain(SS):
    """不重排自我測驗：{key: 每題 qscore}。"""
    return {key: qsc(rank_of(SS[key], np.arange(600))) for key in KEYS}


def plain_mean(P, k=None):
    return float(np.mean([P[key].mean() for key in KEYS if k is None or key[2] == k]))


def fit_tk(SS, grid=TGRID):
    out = {}
    for k in KS:
        v = []
        for T in grid:
            s = []
            for p, d in UNITS:
                L = SS[p, d, k] / T
                m = L.max(1, keepdims=True)
                s.append((m[:, 0] + np.log(np.exp(L - m).sum(1)) - np.diag(L)).mean())
            v.append(np.mean(s))
        out[k] = float(grid[int(np.argmin(v))])
    return out


def gen(rng):
    perm = rng.permutation(600)
    k3, rest = perm[:100], perm[100:]
    k25 = rng.choice(rest, 200, replace=False)
    k1 = rng.choice(rest, 100, replace=False)
    return [(int(c), 3) for c in k3] + [(int(c), 2) for c in k25[:100]] + [(int(c), 5) for c in k25[100:]] + [(int(c), 1) for c in k1]


def qsets(seed=777, nset=8):
    return {(p, d): [gen(np.random.default_rng([POOLS.index(p), d, r, seed])) for r in range(nset)] for p, d in UNITS}


def sim(SS, QS, tk=None):
    """回傳 (每單位擬真 dict, 每題 qscore, 每題 k, T_k)。tk=None 時用 301 點最大概似。"""
    tk = tk or fit_tk(SS)
    per_unit, allq, allk = {}, [], []
    for u, sets in QS.items():
        vals = []
        for q in sets:
            M = np.stack([SS[u + (k,)][c] for c, k in q])
            kk = np.array([k for _, k in q])
            ans = np.array([c for c, _ in q])
            s = qsc(rank_of(rerank_groups(M, kk, tk, 0.5, [[2, 3, 5], [1, 3]], [0.75, 0.75], 1000), ans))
            vals.append(s.mean())
            allq.append(s)
            allk.append(kk)
        per_unit[u] = np.mean(vals)
    return per_unit, np.concatenate(allq), np.concatenate(allk), tk


def summary(name, res, base=None):
    pu, q, kk, tk = res
    line = f'{name}：擬真 {q.mean():.4f}（k=1／2／3／5 ' + '／'.join(f'{q[kk == k].mean():.4f}' for k in KS) + '；T_k ' + '／'.join(f'{tk[k]:.3f}' for k in KS) + '）'
    if base is not None:
        bpu, bq, bkk, _ = base
        du = np.array([pu[u] - bpu[u] for u in UNITS])
        x = q - bq
        t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std() > 0 else 0.0
        line += (f'｜差 {du.mean():+.4f}（{int((du > 0).sum())}／6，public {du[:3].mean():+.4f}、private {du[3:].mean():+.4f}，題單位 t {t:.2f}；k=1／2／3／5 '
                 + '／'.join(f'{(q[kk == k] - bq[bkk == k]).mean():+.4f}' for k in KS) + '）')
    print(line + f'  [{time.time() - T0:.0f} 秒]', flush=True)
    return line
