"""cline28（第六輪，11/21）：experiments/round4/ltr_data.py 的複本（原檔不動）。計算逐行照抄，只改下面三件事：
1. --lmset @清單檔（每行「路徑:成員名」，路徑是 C: 開頭或 runs/ 開頭時照原樣使用，其餘視為相對 runs/）：LM 組改成清單成員，照清單順序累加 rz(成員)、
   除以成員數、再 rz、float32 來回一次（同 experiments/round5/synth_eval_lmset.py 的 lm_group_list）。開頭先確認「原 24 個成員、原順序」
   用清單寫法重算和 LM8.npz 逐位元相同。不給 --lmset 時 LM 組讀 LM8.npz（同原檔）。原檔的 --swap、--tag 不搬（清單寫法涵蓋它）。
2. --out：特徵檔路徑，只准寫在 runs/round6_1121/ 底下。存的鍵與順序和原檔相同（不多存鍵），所以用原 24 個成員時
   要和 runs/round4_1120/C/feat_v26h.npz 逐位元相同（SHA-256 2f70710d…ed10，182,326,011 位元組）。
3. 核對兩邊是同一個基準：--groups（真正新題那一邊的分組檔）九組裡，LM 以外八組要和 runs/groups_v26h.txt 逐字相同、LM 組 γ＝75（vlib.W_LM），
   成員名稱和清單同順序相同；--tk_expect「a,b,c,d」＝第二十八版正式檔的 P1 T_k，這裡擬合的 T_k 印到小數 3 位要逐字相同。
用法（回歸）：python -I -X utf8 experiments/round6/cline28_ltr_data.py --lmset @runs/round6_1121/cline28/v26h/lmset_v26h.txt \
  --groups runs/groups_v26h.txt --tk_expect 0.198,0.140,0.123,0.125 --out runs/round6_1121/cline28/v26h/feat_v26h.npz
記憶體（判斷，沒量過）：約 1～1.5 GB；時間：原檔 22 秒、換 1 個成員 51 秒（runs/round4_1120/C/swaptest_data.log），清單版約 1 分。
──以下是原檔說明──
第四輪 C（11/20）學出來的重排，第一步：組第二十六版 h 的總分與各組矩陣，抽出每題前 N 名的特徵。
- 基準總分照 experiments/round3_1120/v26h_add.py：SS = rz(pre + 40·PB + 75·LM + 2·NG) + 0.3125·Z，核對 T_k 0.198／0.140／0.123／0.125。
- 細成分（暫存區 comp_v26d.npz 的 B16、O、E17、sg、短段、KG、AD、JS）先核對 B16 + 8·O + Σ W_FIX·成分 是否等於 pre_fix，相等才用。
- 每題（每個 (池, 抽樣, k) 的第 i 列）取總分前 N=30 名。特徵只用這一題自己的列（題內名次、分數差、各組分歧）
  和候選自己的登錄盤（等級模型 v2_lv_s33、執色、讓子、手數），不用其他題目的資訊。
- 輸出 runs/round4_1120/C/feat_v26h.npz：SS（float64）、top、特徵（float32）、特徵名稱。只存分數與統計量，沒有棋譜。
用法：python -I -X utf8 experiments/round4/ltr_data.py
11/21 加：--swap "舊成員=路徑:新成員[,...]" --tag 名稱＝B 線換掉 LM 組成員時重做特徵（LM 組照 experiments/round4/ft_eval_swap.py 的 lm_group
  從 24 個成員重算，只換指定成員；其他組不動），輸出 feat_<名稱>.npz，T_k 改成印出新基準的值（不再要求等於第二十六版 h）。
  一個都不換時，重算的 LM 組先核對和 LM8.npz 逐位元相同。"""
import ctypes

_K32 = ctypes.windll.kernel32  # 指定型別：64 位元下不指定時 GetCurrentProcess 的 -1 會被截成 32 位元，SetPriorityClass 失敗（錯誤 6）
_K32.GetCurrentProcess.restype = ctypes.c_void_p
_K32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
assert _K32.SetPriorityClass(_K32.GetCurrentProcess(), 0x4000), '無法降低優先順序'
import os

for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = os.environ.get('LTR_THREADS', '2')  # 11/21 加：執行緒數可由環境變數改
import sys
import time

R3 = 'runs/levers_night_1117/'
sys.path.insert(0, R3 + 'local')
sys.path.insert(0, R3 + 'joint')
sys.path.insert(0, 'src')
import numpy as np

import jlib as J
import vlib as C
from cache import load_cache

import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--lmset', default='')  # cline28：「@清單檔」或「路徑:成員名,...」
ap.add_argument('--groups', default='')  # cline28：真正新題那一邊的分組檔（核對用）
ap.add_argument('--tk_expect', default='')  # cline28：第二十八版正式檔的 P1 T_k（核對用）
ap.add_argument('--out', required=True)  # cline28：特徵檔路徑
a = ap.parse_args()
OUTP = a.out.replace('\\', '/')
assert OUTP.startswith('runs/round6_1121/') and OUTP.endswith('.npz'), '特徵檔只准寫在 runs/round6_1121/ 底下'
N = 30
T0 = time.time()
LMS = [f'lm{t}' for t in [31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46]]
LM_MEMBERS = [(f'tta_full/kgx_B_pldatr_{m}T8_w{w}.npz', f'kgLMT8{m}w{w}') for m in LMS for w in [3, 10]]  # 同 ft_eval_swap.py
GNAME = ['E17', 'sg', '短段', 'KG', 'PB', 'AD', 'JS', 'LM', 'NG']  # cline28：分組檔九組的順序（同 ltr_real_own.py）


def load_member(path, nm):
    """複製自 experiments/round4/ft_eval_swap.py（不改）。"""
    with np.load(path) as z:
        miss = [C.ks(key) for key in C.KEYS if f'{nm}|1500|{C.ks(key)}' not in z.files]
        assert not miss, f'{path} 的 {nm} 缺 {len(miss)} 個鍵，例如 {miss[:3]}'
        m = {key: np.asarray(z[f'{nm}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
    assert all(v.shape == (600, 600) and np.isfinite(v).all() for v in m.values()), f'{nm} 的形狀或數值有問題'
    return m


def parse_lmset(spec):
    """cline28：複製自 experiments/round5/synth_eval_lmset.py 的 parse_lmset（拿掉名稱欄）。「@清單檔」或「路徑:成員名,...」→ [(絕對路徑, 成員名)]。"""
    items = open(spec[1:], encoding='utf-8').read().split() if spec.startswith('@') else spec.split(',')
    out = []
    for it in filter(None, (s.strip() for s in items)):
        p, nm = it.rsplit(':', 1)
        out.append((p if (p[:2].upper() == 'C:' or p.startswith(C.R)) else C.R + p, nm))
    assert out, '成員清單是空的'
    return out


def lm_group_list(members):
    """cline28：複製自 synth_eval_lmset.py 的 lm_group_list（不改）。照清單順序累加 rz(成員)、除以成員數、再 rz，最後 float32 來回一次。"""
    acc = {key: 0.0 for key in C.KEYS}
    for p, nm in members:
        m = load_member(p, nm)
        for key in C.KEYS:
            acc[key] = acc[key] + C.rz(m[key])
    return {key: C.rz(acc[key] / len(members)).astype(np.float32).astype(np.float64) for key in C.KEYS}


def read_groups(path):
    """cline28：分組檔 →［(γ, [成員名])］九組，讀法同 ltr_real_own.py。"""
    G = open(path, encoding='utf-8').read().strip()
    parts = [(float(p.split(':', 1)[0]), p.split(':', 1)[1].split(',')) for p in G.split(';') if p]
    assert len(parts) == len(GNAME), f'{path} 應有 {len(GNAME)} 組，實際 {len(parts)} 組'
    return parts
L5 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11'), ('8', 'b8'), ('14', 'b14')]
K3 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11')]
TK_V26H = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.125}
FINE = ['B16', 'O', 'E17', 'sg', '短段', 'KG', 'AD', 'JS']
MAIN = ['pre', 'PB', 'LM', 'NG', 'Z']


def pb_group():
    """PB 組 16 個成員，和 v26h_add.py 的 pb_group 相同。"""
    mem = [(f'tta_full/kgx_B_pldatr_T8_{Ly}_w{w}.npz', f'kgTST8{x}w{w}') for w in [3, 10] for x, Ly in L5]
    mem += [(f'kgx_B_pldatr_s1_r5k_{Ly}_w{w}.npz', f'kgTSK{x}w{w}') for w in [3, 10] for x, Ly in K3]
    acc = {key: 0.0 for key in C.KEYS}
    for f, nm in mem:
        with np.load(C.R + f) as z:
            for key in C.KEYS:
                acc[key] = acc[key] + C.rz(z[f'{nm}|1500|{C.ks(key)}'])
    return {key: C.rz(acc[key] / len(mem)) for key in C.KEYS}


def splits(idx, draws):
    """複製自 experiments/selftest_v6add.py 的 splits（不改）：每格 (登錄盤列表, 題目盤列表)。"""
    out = {}
    for p in ['public', 'private']:
        cand = idx[(idx.pool == p) & (idx.kind == 'cand')]
        prow = [g.index.to_numpy() for _, g in cand.groupby('key', sort=False)]
        for d in range(draws):
            rng = np.random.default_rng(d)
            perms = [rng.permutation(10) for _ in prow]
            for k in J.KS:
                out[p, d, k] = ([list(prow[i][perms[i][k:]]) for i in range(600)], [list(prow[i][perms[i][:k]]) for i in range(600)])
    return out


ORIG = [(C.R + f, nm) for f, nm in LM_MEMBERS]
LMSET = parse_lmset(a.lmset) if a.lmset else []
IS_ORIG = not LMSET or LMSET == ORIG  # 原 24 個成員、原順序＝第二十六版 h
if a.groups:  # cline28：真正新題那一邊的分組檔要和這裡的自我測驗基準對得上
    gp, g0 = read_groups(a.groups), read_groups(C.R + 'groups_v26h.txt')
    for i, nm in enumerate(GNAME):
        if nm != 'LM':
            assert gp[i] == g0[i], f'分組檔的 {nm} 組和 groups_v26h.txt 不同'
    lm_names = [nm for _, nm in (LMSET or ORIG)]
    assert gp[GNAME.index('LM')][0] == C.W_LM, f'分組檔 LM 組的 γ {gp[GNAME.index("LM")][0]} 不是 {C.W_LM}'
    assert gp[GNAME.index('LM')][1] == lm_names, '分組檔 LM 組的成員和清單不同（名稱或順序）'
    print(f'分組檔核對：{a.groups} 的 LM 以外八組和 groups_v26h.txt 相同；LM 組 γ {C.W_LM:g}、{len(lm_names)} 個成員和清單同順序相同'
          f'（不同的 {len(set(lm_names))} 個；kgLMT8lmR {sum(x.startswith("kgLMT8lmR") for x in lm_names)} 個、kgLMT8lm3 {sum(x.startswith("kgLMT8lm3") for x in lm_names)} 個）', flush=True)
pre, _, LM, Z = C.load_base()
if LMSET:
    LM0 = lm_group_list(ORIG)
    assert all(np.array_equal(LM0[key], LM[key]) for key in C.KEYS), '清單寫法重算原 24 個成員的 LM 組和 LM8.npz 不同，--lmset 不能用'
    del LM0
    LM = lm_group_list(LMSET)
    print(f'LM 組改用清單 {a.lmset}：{len(LMSET)} 個成員（不同的 {len(set(nm for _, nm in LMSET))} 個）；原 24 個成員用清單寫法重算和 LM8.npz 逐位元相同'
          f'{"；清單就是原 24 個成員" if IS_ORIG else ""}［{time.time() - T0:.0f} 秒］', flush=True)
PB = pb_group()
H = {}
for f in ['nb/NT8_public.npz', 'nb/NT8_private.npz']:
    with np.load(R3 + 'local/' + f) as z:
        H.update({k: z[k] for k in z.files if k.split('|')[0] in {'NT8LN5', 'NT8LN20'}})
NG = {key: C.rz((C.rz(H[f'NT8LN5|1500|{C.ks(key)}']) + C.rz(H[f'NT8LN20|1500|{C.ks(key)}'])) / 2) for key in C.KEYS}
del H
SS = {key: C.rz(pre[key] + C.W_PB * PB[key] + C.W_LM * LM[key] + 2.0 * NG[key]) + C.Z_W * Z[key] for key in C.KEYS}
tk = J.fit_tk(SS)
assert not IS_ORIG or all(abs(tk[k] - TK_V26H[k]) < 0.002 for k in J.KS), tk
print(('基準＝第二十六版 h' if IS_ORIG else '基準＝第二十六版 h 換 LM 組（清單）') + '，T_k ' + '／'.join(f'{tk[k]:.3f}' for k in J.KS) + f'［{time.time() - T0:.0f} 秒］', flush=True)
if a.tk_expect:  # cline28：和第二十八版正式檔的 P1 T_k（小數 3 位）逐字相同，才算同一個基準
    got = ','.join(f'{tk[k]:.3f}' for k in J.KS)
    assert got == a.tk_expect, f'這裡擬合的 T_k {got} 和正式檔的 {a.tk_expect} 不同：自我測驗基準和正式檔可能不是同一個'
    print(f'T_k 核對：和正式檔的 {a.tk_expect} 逐字相同', flush=True)

# 細成分核對
zf = np.load(C.V26D)
dmax, smax = 0.0, 0.0
for key in C.KEYS:
    s = zf[f'B16|{C.ks(key)}'].astype(np.float64) + C.O_W * zf[f'O|{C.ks(key)}'].astype(np.float64)
    for n, w in C.W_FIX.items():
        s = s + w * zf[f'{n}|{C.ks(key)}'].astype(np.float64)
    dmax = max(dmax, float(np.abs(s - pre[key]).max()))
    smax = max(smax, float(np.abs(pre[key]).max()))
USE_FINE = dmax < 1e-3 * smax
print(f'細成分核對：B16 + 8·O + Σ W_FIX·成分 對 pre_fix 的最大絕對差 {dmax:.2e}（pre 最大絕對值 {smax:.1f}）→ {"相等，使用細成分" if USE_FINE else "不相等，不用細成分"}', flush=True)
assert USE_FINE, 'cline28：細成分核對沒過（vlib.V26D 指向暫存區的 comp_v26d.npz），特徵名稱會和第二十七版的模型對不上，不能用'

# 等級模型、執色、讓子、手數（只用題目盤與候選自己的登錄盤）
idx = load_cache('data/cache/tests_1111')[0]
zl = np.load(C.R + 'level/v2_lv_s33.npz')
assert (zl['key'].astype(str) == idx['key'].astype(str).to_numpy()).all(), '等級模型輸出和索引的順序不同'
tx = zl['tests'].astype(np.float64)
tx = np.exp(tx - tx.max(1, keepdims=True))
tx /= tx.sum(1, keepdims=True)
isb = (idx['color'].to_numpy() == 'B').astype(np.float64)
hd = (idx['hd'].to_numpy() > 0).astype(np.float64)
lnm = np.log(idx['n_moves'].to_numpy().astype(np.float64))
SP = splits(idx, 3)
AR = np.arange(10, dtype=np.float64)

names = []
for g in MAIN + (FINE if USE_FINE else []):
    names += [f'{g}:值', f'{g}:差頂', f'{g}:log名次']
names += ['總分/T', '總分差頂/T', 'log題內位置', '題熵', '題第一第二差',
          '三組值標準差', '五組第一名數', '五組最小log名次', '三組log名次全距',
          'k1', 'k2', 'k3', 'k5',
          '題等級', '候選等級', '等級差', '等級差絕對值', '等級分布重疊',
          '題執黑比例', '候選執黑比例', '執黑比例差', '題讓子比例', '候選讓子比例',
          '題log手數', '候選log手數', 'log手數差']
store = {'names': np.array(names), 'tk': np.array([tk[k] for k in J.KS]), 'N': np.array(N), 'use_fine': np.array(USE_FINE)}
rows = np.arange(600)[:, None]
for key in C.KEYS:
    p, d, k = key
    S = SS[key]
    tau = tk[k]
    top = np.argsort(-S, 1, kind='stable')[:, :N]
    groups = {'pre': pre[key], 'PB': PB[key], 'LM': LM[key], 'NG': NG[key], 'Z': Z[key]}
    if USE_FINE:
        groups.update({n: zf[f'{n}|{C.ks(key)}'].astype(np.float64) for n in FINE})
    F, V, RK = [], {}, {}
    for g, X in groups.items():
        Xr = C.rz(X)
        v = Xr[rows, top]
        r = (Xr[:, None, :] > v[:, :, None]).sum(2)
        F += [v, v - Xr.max(1, keepdims=True), np.log1p(r)]
        V[g], RK[g] = v, r
    L = S / tau
    sb = L[rows, top]
    m = L.max(1, keepdims=True)
    pr = np.exp(L - m)
    pr /= pr.sum(1, keepdims=True)
    ent = -(pr * np.log(np.maximum(pr, 1e-300))).sum(1)
    one = np.ones((600, N))
    F += [sb, sb - sb[:, :1], np.log1p(np.arange(N))[None] * one, ent[:, None] * one, (sb[:, 0] - sb[:, 1])[:, None] * one]
    F += [np.std([V[g] for g in ['pre', 'PB', 'LM']], 0), sum((RK[g] == 0) for g in MAIN).astype(np.float64),
          np.log1p(np.min([RK[g] for g in MAIN], 0)),
          np.ptp([np.log1p(RK[g]) for g in ['pre', 'PB', 'LM']], 0)]
    F += [one * float(k == kk) for kk in J.KS]
    reg, qst = SP[key]
    qd = np.array([tx[r].mean(0) for r in qst])
    cd = np.array([tx[r].mean(0) for r in reg])
    eq, ec = qd @ AR, cd @ AR
    F += [eq[:, None] * one, ec[top], eq[:, None] - ec[top], np.abs(eq[:, None] - ec[top]),
          np.sqrt(qd[:, None, :] * cd[top]).sum(2)]
    qb, cb = np.array([isb[r].mean() for r in qst]), np.array([isb[r].mean() for r in reg])
    qh, ch = np.array([hd[r].mean() for r in qst]), np.array([hd[r].mean() for r in reg])
    ql, cl = np.array([lnm[r].mean() for r in qst]), np.array([lnm[r].mean() for r in reg])
    F += [qb[:, None] * one, cb[top], qb[:, None] - cb[top], qh[:, None] * one, ch[top],
          ql[:, None] * one, cl[top], ql[:, None] - cl[top]]
    Xf = np.stack(F, 2).astype(np.float32)
    assert Xf.shape == (600, N, len(names)) and np.isfinite(Xf).all(), (Xf.shape, len(names))
    store[f'{C.ks(key)}|X'] = Xf
    store[f'{C.ks(key)}|top'] = top.astype(np.int16)
    store[f'{C.ks(key)}|SS'] = S
    inN = (top == np.arange(600)[:, None]).any(1)
    print(f'{C.ks(key)}：正解在前 {N} 名 {inN.mean():.3f}、第 1 名 {(top[:, 0] == np.arange(600)).mean():.3f}；'
          f'正解的等級差絕對值平均 {np.abs(eq - ec).mean():.2f}［{time.time() - T0:.0f} 秒］', flush=True)
np.savez(OUTP, **store)
print(f'特徵 {len(names)} 維，存到 {OUTP}［{time.time() - T0:.0f} 秒］')
