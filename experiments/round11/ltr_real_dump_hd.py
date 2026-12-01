# 第十一輪複製版（11/24）：複製自 experiments/round10_dir/M/ltr_real_dump_e0.py（原檔不動），只加 --hdbeta β：在扣完 E0 之後、P1 之前，
#   把 S 減 β·0.7·T_k·HD（β 負＝加；T_k 用 --tk），HD＝題目盤讓先序列的 Beta 先驗序列預測對數機率（src/meta.py 的 hd_prior、beta_ll；
#   先驗只用本池 600 位候選的全部 10 盤登錄盤）。β＝0 時和原檔完全相同；β≠0 時另存 HD 矩陣到 --out.hd.npz 給獨立核對。
# 第十輪複製版（11/24）：複製自 experiments/round9/ltr_real_dump_add.py（原檔不動），只加 --e0beta β：在 P1 之前（加完 O1 的 Δ 之後）
#   把 S 減 β·0.7·T_k·E0（T_k 用 --tk，也就是這一路自己的），E0＝題目裡一般棋（hd＝0）題目盤的執色在候選執黑傾向下的對數概似比
#   （候選全部 10 盤登錄盤、Beta 收縮，μ 與 a 只用本池登錄盤）。β＝0 時和原檔完全相同；β≠0 時另存 E0 矩陣到 --out.e0.npz 給獨立核對。
# 第九輪複製版（11/23）：複製自 experiments/round5/ltr_real_dump.py（原檔不動），只加 --add「正式分數檔:γ:盤數」：
#   在 P1 之前，把新成員照 synth_eval_choice.py 的寫法加在總分的 rz 裡（γ·rz(成員)，只加在指定盤數的題），
#   改變量 Δ 同時加到基準 S 與重排 S2（第八輪 design.md 4.5 的 R3；LTR 成員與 T_k 固定）。不給 --add 時和原檔完全相同。
# 分析用複製版（scratchpad）：和 experiments/round4/ltr_real_own.py 相同，只多存每池 P1 的排序分數矩陣到 --out.npz
"""【C_review 11/21 複製版：複製自 experiments/round4/ltr_real.py，只加「每池自學」模型（ltr_review_cv.py --saveown 的 W_own_池）的讀法，其他不動；原檔不動。】
第四輪 C（11/21）學出來的重排，正式版第二步：把 ltr_train.py --final 存的權重套到兩池真正的新題（各 400 題），再做 P1、寫提交檔。
- 總分直接用 experiments/variant_real.py 的 scores()（runs/comp_real_v21.npz 的 B、O、Z 加 runs/head/ 的各組成員，分組讀 --groups 檔），
  和第二十六版 h 正式流程同一份程式碼；另外照 ltr_data.py 的拆法重組各組矩陣，核對重組的總分和 scores() 最大差 < 1e-9。
- 特徵和 ltr_data.py 相同（名稱逐一核對 feat_v26h.npz），每題只用這一題自己的列、這一題自己的題目盤，與候選自己的登錄盤
  （真正新題的登錄盤＝候選全部 10 盤）；標準化用該池自己的自我測驗統計量（--final 存的 mu_池、sd_池），不跨池、不用其他新題。
- 只改盤數在模型 kapply 裡的題（選定設定是每題 1 盤），改法同 ltr_train.py：前 N 名分數 += T_k·g，g＝每個成員線性分數做 cond 調整後平均。
- P1 用 excl_lib.rerank_bp（同 variant_real.py --bp 0.7,0.5,60 --excl_groups "2,3,5|1,3"），T_k 用 --tk（兩池交叉驗收印的「新版 T_k」）。
- --zero 1：不重排、T_k 用第二十六版 h，寫出的提交檔應和 --ref 逐列相同（核對整條流程）。
只讀分數檔與索引，只印統計量；提交檔寫到 --out（預設在 runs/round4_1120/C/，不放 submissions/，要不要上傳由主對話決定）。
用法：python -I -X utf8 experiments/round4/ltr_real.py --zero 1 --out runs/round4_1120/C/sub_ltr_zero.csv
     python -I -X utf8 experiments/round4/ltr_real.py --model runs/round4_1120/C/ltr_final.npz --tk 0.196,0.140,0.123,0.125 --out runs/round4_1120/C/sub_ltr.csv
--model 可以是 ltr_train.py --final（兩池一起學）或 --finalx（交叉套用：每池用另一池學的成員）的輸出，程式自己判斷。"""
import ctypes

_K32 = ctypes.windll.kernel32  # 指定型別：64 位元下不指定時 GetCurrentProcess 的 -1 會被截成 32 位元，SetPriorityClass 失敗（錯誤 6）
_K32.GetCurrentProcess.restype = ctypes.c_void_p
_K32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
assert _K32.SetPriorityClass(_K32.GetCurrentProcess(), 0x4000), '無法降低優先順序'
import os

NT = os.environ.get('LTR_THREADS', '2')
for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = NT
import argparse
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/excl')
import numpy as np
import pandas as pd

from cache import load_cache
from excl_lib import rerank_bp
from meta import beta_ll, hd_prior
from variant_real import rz, scores

R = 'runs/'
KS = [1, 2, 3, 5]
MAIN = ['pre', 'PB', 'LM', 'NG', 'Z']
FINE = ['B16', 'O', 'E17', 'sg', '短段', 'KG', 'AD', 'JS']
GNAME = ['E17', 'sg', '短段', 'KG', 'PB', 'AD', 'JS', 'LM', 'NG']  # 分組檔九組的順序（runs/groups_v26h.txt）
FIXG = {'E17', 'sg', '短段', 'KG', 'AD', 'JS'}  # 併進 pre 的固定組
O_W, Z_W = 8.0, 0.3125
AR = np.arange(10, dtype=np.float64)

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='')
ap.add_argument('--tk', default='0.198,0.140,0.123,0.125')
ap.add_argument('--groups', default=R + 'groups_v26h.txt')
ap.add_argument('--ref', default='submissions/sub_1117_v26h.csv')
ap.add_argument('--feat', default=R + 'round4_1120/C/feat_v26h.npz')
ap.add_argument('--zero', type=int, default=0)
ap.add_argument('--out', required=True)
ap.add_argument('--add', default='')  # 第九輪：「正式分數檔:γ:盤數1,盤數2」，例如 C:/路徑/formal.npz:8:1
ap.add_argument('--e0beta', type=float, default=0.0)  # 第十輪：E0 的 β（0＝不加）
ap.add_argument('--hdbeta', type=float, default=0.0)  # 第十一輪：HD 的 β（0＝不加，負＝加）
a = ap.parse_args()
if a.add:
    ADDP, ADDG, ADDK = a.add.rsplit(':', 2)
    ADDG, ADDK = float(ADDG), [int(x) for x in ADDK.split(',')]
    ADDZ = np.load(ADDP)
T0 = time.time()
assert a.zero or a.model, '要給 --model（ltr_train.py --final 的輸出），或 --zero 1 做核對'
G = open(a.groups, encoding='utf-8').read().strip()
parts = [(float(p.split(':', 1)[0]), p.split(':', 1)[1].split(',')) for p in G.split(';') if p]
assert len(parts) == len(GNAME), f'分組檔應有 {len(GNAME)} 組，實際 {len(parts)} 組'
comp = np.load(R + 'comp_real_v21.npz', allow_pickle=False)
cache = {}
SS0 = scores(G, O_W, Z_W, comp, cache)  # 和正式流程同一份程式碼
TKP = dict(zip(KS, map(float, a.tk.split(','))))
with np.load(a.feat) as zf:
    NAMES = [str(x) for x in zf['names']]
    TKF = dict(zip(KS, [float(x) for x in zf['tk']]))
if not a.zero:
    Mz = np.load(a.model)
    CH, N = [str(x) for x in Mz['names']], int(Mz['N'])
    KAP = [int(x) for x in Mz['kapply']]
    assert str(Mz['mode']) == 'cond' and str(Mz['model']) in ('lin', 'link')
    assert np.allclose(Mz['tk'], [TKF[k] for k in KS]), '模型的 T_k 和特徵檔不同'
    SEL = [NAMES.index(n) for n in CH]
    if 'W_own_public' in Mz.files:  # C_review 加：ltr_review_cv.py --saveown，每池真正新題只用本池自己學的成員（合 Q10 最嚴格的讀法）
        WB = {p_: (Mz[f'W_own_{p_}'], Mz[f'b_own_{p_}']) for p_ in ['public', 'private']}
        print(f'模型 {a.model}（每池自學：public 新題用 public 自己學的 {len(WB["public"][0])} 個成員、private 新題用 private 自己學的 {len(WB["private"][0])} 個；'
              f'{int(Mz["folds"])} 折 × 成員平均）：特徵 {len(CH)} 維、前 N={N}、套用 k={KAP}；P1 T_k {a.tk}', flush=True)
    elif 'W_public' in Mz.files:  # ltr_train.py --finalx：交叉套用，每池真正新題用另一池學的成員（和兩池交叉驗收的模型相同）
        WB = {p_: (Mz[f'W_{q_}'], Mz[f'b_{q_}']) for p_, q_ in [('public', 'private'), ('private', 'public')]}
        print(f'模型 {a.model}（交叉套用：public 新題用 private 學的 {len(WB["public"][0])} 個成員、private 新題用 public 學的 {len(WB["private"][0])} 個）：'
              f'特徵 {len(CH)} 維、前 N={N}、套用 k={KAP}、固定輪數「{Mz["fixep"]}」（空白＝池內驗選）；P1 T_k {a.tk}', flush=True)
    else:
        WB = {p_: (Mz['W'], Mz['b']) for p_ in ['public', 'private']}
        print(f'模型 {a.model}（兩池一起學）：{len(Mz["W"])} 個成員、特徵 {len(CH)} 維、前 N={N}、套用 k={KAP}、輪數 {list(Mz["epochs"])}；P1 T_k {a.tk}', flush=True)

idx = load_cache('data/cache/tests_1111')[0]
zl = np.load(R + 'level/v2_lv_s33.npz')
assert (zl['key'].astype(str) == idx['key'].astype(str).to_numpy()).all(), '等級模型輸出和索引的順序不同'
tx = zl['tests'].astype(np.float64)
tx = np.exp(tx - tx.max(1, keepdims=True))
tx /= tx.sum(1, keepdims=True)
isb = (idx['color'].to_numpy() == 'B').astype(np.float64)
hd = (idx['hd'].to_numpy() > 0).astype(np.float64)
lnm = np.log(idx['n_moves'].to_numpy().astype(np.float64))


def group_mats(pool):
    """照 ltr_data.py 的拆法：pre（B＋8·O＋固定組）、PB、LM、NG、Z 與八個細成分；γ 讀分組檔。"""
    q, c = list(comp[f'questions_{pool}']), list(comp[f'cands_{pool}'])
    out = {'B16': comp[f'B|{pool}'].astype(np.float64), 'O': comp[f'O|{pool}'].astype(np.float64), 'Z': comp[f'Z|{pool}'].astype(np.float64)}
    gam = {}
    for nm, (g, names) in zip(GNAME, parts):
        zt = []
        for m in names:
            h = cache[m]
            assert list(h[f'q_{pool}']) == q and list(h[f'c_{pool}']) == c
            zt.append(rz(h[f'S_{pool}'].astype(np.float64)))
        out[nm], gam[nm] = rz(sum(zt) / len(zt)), g
    out['pre'] = out['B16'] + O_W * out['O'] + sum(gam[n] * out[n] for n in FIXG)
    S = rz(out['pre'] + gam['PB'] * out['PB'] + gam['LM'] * out['LM'] + gam['NG'] * out['NG']) + Z_W * out['Z']
    return out, S


def feats(pool, S, grp, k, n, at=None):
    """ltr_data.py 的特徵（同名、同順序），題＝真正新題，登錄盤＝候選全部 10 盤。at＝(等級機率, 執黑, 讓子, log手數)，核對用。"""
    tx_, isb_, hd_, lnm_ = at if at is not None else (tx, isb, hd, lnm)
    rows = np.arange(len(S))[:, None]
    top = np.argsort(-S, 1, kind='stable')[:, :n]
    F, V, RK, names = [], {}, {}, []
    for g in MAIN + FINE:
        Xr = rz(grp[g])
        v = Xr[rows, top]
        r = (Xr[:, None, :] > v[:, :, None]).sum(2)
        F += [v, v - Xr.max(1, keepdims=True), np.log1p(r)]
        V[g], RK[g] = v, r
        names += [f'{g}:值', f'{g}:差頂', f'{g}:log名次']
    tau = np.array([TKF[int(x)] for x in k])[:, None]
    L = S / tau
    sb = L[rows, top]
    m = L.max(1, keepdims=True)
    pr = np.exp(L - m)
    pr /= pr.sum(1, keepdims=True)
    ent = -(pr * np.log(np.maximum(pr, 1e-300))).sum(1)
    one = np.ones((len(S), n))
    F += [sb, sb - sb[:, :1], np.log1p(np.arange(n))[None] * one, ent[:, None] * one, (sb[:, 0] - sb[:, 1])[:, None] * one]
    F += [np.std([V[g] for g in ['pre', 'PB', 'LM']], 0), sum((RK[g] == 0) for g in MAIN).astype(np.float64),
          np.log1p(np.min([RK[g] for g in MAIN], 0)), np.ptp([np.log1p(RK[g]) for g in ['pre', 'PB', 'LM']], 0)]
    F += [one * (k == kk)[:, None] for kk in KS]
    sub = idx[idx['pool'] == pool]
    qr = sub[sub['kind'] == 'query'].groupby('key', sort=False).groups
    cr = sub[sub['kind'] == 'cand'].groupby('key', sort=False).groups
    qrows = [np.asarray(qr[x]) for x in comp[f'questions_{pool}']]
    crows = [np.asarray(cr[x]) for x in comp[f'cands_{pool}']]
    assert all(len(r) == kk for r, kk in zip(qrows, k)) and all(len(r) == 10 for r in crows)
    qd = np.array([tx_[r].mean(0) for r in qrows])
    cd = np.array([tx_[r].mean(0) for r in crows])
    eq, ec = qd @ AR, cd @ AR
    F += [eq[:, None] * one, ec[top], eq[:, None] - ec[top], np.abs(eq[:, None] - ec[top]), np.sqrt(qd[:, None, :] * cd[top]).sum(2)]
    qb, cb = np.array([isb_[r].mean() for r in qrows]), np.array([isb_[r].mean() for r in crows])
    qh, ch = np.array([hd_[r].mean() for r in qrows]), np.array([hd_[r].mean() for r in crows])
    ql, cl = np.array([lnm_[r].mean() for r in qrows]), np.array([lnm_[r].mean() for r in crows])
    F += [qb[:, None] * one, cb[top], qb[:, None] - cb[top], qh[:, None] * one, ch[top], ql[:, None] * one, cl[top], ql[:, None] - cl[top]]
    names += ['總分/T', '總分差頂/T', 'log題內位置', '題熵', '題第一第二差', '三組值標準差', '五組第一名數', '五組最小log名次', '三組log名次全距',
              'k1', 'k2', 'k3', 'k5', '題等級', '候選等級', '等級差', '等級差絕對值', '等級分布重疊',
              '題執黑比例', '候選執黑比例', '執黑比例差', '題讓子比例', '候選讓子比例', '題log手數', '候選log手數', 'log手數差']
    assert names == NAMES, '特徵名稱和 feat_v26h.npz 不同'
    X = np.stack(F, 2)
    assert np.isfinite(X).all()
    return X, top


def lse(x):
    m = x.max()
    return m + np.log(np.exp(x - m).sum())


def e0_matrix(pool):
    """第十輪 E0（400 題 × 600 位候選）：題目裡 hd＝0 題目盤的執黑盤數·log(p̂/μ)＋執白盤數·log((1−p̂)/(1−μ))。
    p̂＝(B＋a·μ)/(n＋a)，B、n＝候選全部 10 盤登錄盤（含讓先棋）的執黑盤數與盤數；μ、a 只用本池 600 位候選的登錄盤。"""
    sub = idx[idx['pool'] == pool]
    qr = sub[sub['kind'] == 'query'].groupby('key', sort=False).groups
    cr = sub[sub['kind'] == 'cand'].groupby('key', sort=False).groups
    qrows = [np.asarray(qr[x]) for x in comp[f'questions_{pool}']]
    crows = [np.asarray(cr[x]) for x in comp[f'cands_{pool}']]
    assert len(crows) == 600 and all(len(r) == 10 for r in crows)
    n = np.array([len(r) for r in crows], dtype=np.float64)
    B = np.array([isb[r].sum() for r in crows])
    mu = B.sum() / n.sum()
    vp = max(np.var(B / n) - mu * (1 - mu) * np.mean(1 / n), 1e-4)
    aa = mu * (1 - mu) / vp - 1
    ph = (B + aa * mu) / (n + aa)
    ev = 1.0 - hd
    nb0 = np.array([(isb[r] * ev[r]).sum() for r in qrows])
    nw0 = np.array([((1 - isb[r]) * ev[r]).sum() for r in qrows])
    E0 = nb0[:, None] * np.log(ph / mu)[None, :] + nw0[:, None] * np.log((1 - ph) / (1 - mu))[None, :]
    return E0, mu, aa, nb0, nw0


def hd_matrix(pool):
    """第十一輪 HD（400 題 × 600 位候選）：題目盤讓先序列在候選讓先傾向下的 Beta 先驗序列預測對數機率。
    p0、tau 用 src/meta.py 的 hd_prior（動差法），只用本池 600 位候選的全部 10 盤登錄盤；題目盤只拿來打分。"""
    sub = idx[idx['pool'] == pool]
    qr = sub[sub['kind'] == 'query'].groupby('key', sort=False).groups
    cr = sub[sub['kind'] == 'cand'].groupby('key', sort=False).groups
    qrows = [np.asarray(qr[x]) for x in comp[f'questions_{pool}']]
    crows = [np.asarray(cr[x]) for x in comp[f'cands_{pool}']]
    assert len(crows) == 600 and all(len(r) == 10 for r in crows)
    hi = hd.astype(int)
    p0, tau = hd_prior(crows, hi)
    xc = np.array([hi[r].sum() for r in crows], float)
    nc = np.array([len(r) for r in crows], float)
    HD = np.stack([beta_ll(xc, nc, hi[r], p0, tau) for r in qrows])
    nq1 = int(sum(hi[r].sum() for r in qrows))
    return HD, p0, tau, nq1


HDDUMP = {}
E0DUMP = {}
DUMP = {}
ref = pd.read_csv(a.ref)
rows_out = []
for pool, pre_ in [('public', 'pub2'), ('private', 'priv2')]:
    k = comp[f'k|{pool}']
    grp, S1 = group_mats(pool)
    S = SS0[pool]
    d = float(np.abs(S1 - S).max())
    assert d < 1e-9, f'{pool} 重組的總分和 scores() 最大差 {d}'
    S2 = S.copy()
    DLT = None
    if a.add:
        assert list(ADDZ[f'q_{pool}']) == list(comp[f'questions_{pool}']) and list(ADDZ[f'c_{pool}']) == list(comp[f'cands_{pool}']), '新成員的題目或候選順序不同'
        gm = dict(zip(GNAME, [g for g, _ in parts]))
        inner = grp['pre'] + gm['PB'] * grp['PB'] + gm['LM'] * grp['LM'] + gm['NG'] * grp['NG']
        sel_ = np.isin(np.asarray(k), ADDK).astype(np.float64)[:, None]
        Xa = rz(rz(ADDZ[f'S_{pool}'].astype(np.float64)))
        DLT = (rz(inner + ADDG * sel_ * Xa) + Z_W * grp['Z']) - S1
        assert not DLT[sel_[:, 0] == 0].any(), '沒加新成員的題應該完全不變'
        print(f'{pool}：加新成員 {os.path.basename(ADDP)}（γ {ADDG:g}、盤數 {ADDK}，{int(sel_.sum())} 題）；P1 之前的總分第一名因此改變 {int((np.argmax(S + DLT, 1) != np.argmax(S, 1)).sum())} 題', flush=True)
    if not a.zero:
        X, top = feats(pool, S, grp, k, N)
        # 只用該題自己的資訊：其他 395 題的列（總分與各組矩陣）和它們的題目盤屬性全換成亂數，抽查的 5 題特徵與前 N 名必須不變
        rng = np.random.default_rng(5)
        keep = rng.choice(len(S), 5, replace=False)
        oth = np.setdiff1d(np.arange(len(S)), keep)
        S_ = S.copy()
        S_[oth] = rng.standard_normal((len(oth), S.shape[1]))
        grp_ = {g: M.copy() for g, M in grp.items()}
        for M in grp_.values():
            M[oth] = rng.standard_normal((len(oth), M.shape[1]))
        qsub = idx[(idx['pool'] == pool) & (idx['kind'] == 'query')]
        gq = qsub.index[~qsub['key'].isin(comp[f'questions_{pool}'][keep])].to_numpy()
        at = [tx.copy(), isb.copy(), hd.copy(), lnm.copy()]
        at[0][gq] = rng.dirichlet(np.ones(tx.shape[1]), len(gq))
        for j_ in (1, 2, 3):
            at[j_][gq] = rng.random(len(gq))
        X_, top_ = feats(pool, S_, grp_, k, N, at)
        dl = float(np.abs(X_[keep] - X[keep]).max())
        assert np.array_equal(top_[keep], top[keep]) and dl < 1e-12, dl
        print(f'{pool}：只用本題資訊核對通過（其他 {len(oth)} 題的列與 {len(gq)} 盤題目盤屬性換成亂數，抽查 5 題的前 {N} 名相同、特徵最大差 {dl:.1e}）', flush=True)
        Xs = (X[:, :, SEL] - Mz[f'mu_{pool}']) / Mz[f'sd_{pool}']  # 標準化一律用本池自己的自我測驗統計量
        W, Bb = WB[pool]
        nch = 0
        for i in np.flatnonzero(np.isin(k, KAP)):
            ki = KS.index(int(k[i])) if str(Mz['model']) == 'link' else 0
            b0 = S[i, top[i]] / TKF[int(k[i])]
            gs = []
            for e in range(len(W)):
                g = Xs[i] @ W[e, ki] + Bb[e, ki]
                gs.append(g - (lse(b0 + g) - lse(b0)))
            S2[i, top[i]] += TKF[int(k[i])] * np.mean(gs, 0)
            nch += int(np.argmax(S2[i]) != np.argmax(S[i]))
        mf = Xs[np.isin(k, KAP)].reshape(-1, len(CH)).mean(0)
        print(f'{pool}：重排 {int(np.isin(k, KAP).sum())} 題（盤數 {KAP}），重排前（不做 P1）第一名改變 {nch} 題；'
              f'標準化後各特徵在這些題的平均（自我測驗上是 0）：絕對值中位數 {np.median(np.abs(mf)):.3f}、最大 {np.abs(mf).max():.3f}（{CH[int(np.abs(mf).argmax())]}）［{time.time() - T0:.0f} 秒］', flush=True)
    if DLT is not None:
        S2 = S2 + DLT
    if a.e0beta:
        E0, mu_, a_, nb0, nw0 = e0_matrix(pool)
        tq = np.array([TKP[int(x)] for x in k], dtype=np.float64)[:, None] * 0.7
        S2e = S2 - a.e0beta * tq * E0
        print(f'{pool}：E0 β{a.e0beta:g}（μ {mu_:.4f}、a {a_:.2f}；題目的一般棋盤 執黑 {int(nb0.sum())}、執白 {int(nw0.sum())}；'
              f'有一般棋盤的題 {int(((nb0 + nw0) > 0).sum())}）；P1 之前第一名因此改變 {int((np.argmax(S2e, 1) != np.argmax(S2, 1)).sum())} 題', flush=True)
        E0DUMP[pool] = (E0, np.array([mu_, a_]), nb0, nw0, S2.copy(), np.array([TKP[x] for x in KS]))
        S2 = S2e
    if a.hdbeta:
        HD, p0_, tau_, nq1 = hd_matrix(pool)
        tq = np.array([TKP[int(x)] for x in k], dtype=np.float64)[:, None] * 0.7
        S2h = S2 - a.hdbeta * tq * HD
        print(f'{pool}：HD β{a.hdbeta:+g}（p0 {p0_:.4f}、tau {tau_:.3f}；題目盤讓先 {nq1} 盤）；P1 之前第一名因此改變 '
              f'{int((np.argmax(S2h, 1) != np.argmax(S2, 1)).sum())} 題', flush=True)
        HDDUMP[pool] = (HD, np.array([p0_, tau_]), S2.copy(), np.array([TKP[x] for x in KS]))
        S2 = S2h
    P = rerank_bp(S2, k, TKP, 0.7, [[2, 3, 5], [1, 3]], [0.5, 0.5], 60)
    DUMP[pool] = (P, np.asarray(k), np.asarray(comp[f'questions_{pool}']), np.asarray(comp[f'cands_{pool}']))
    q, c = comp[f'questions_{pool}'], comp[f'cands_{pool}']
    top5 = np.argsort(-P, axis=1, kind='stable')[:, :5]
    rr = [[q[i]] + [c[j] for j in top5[i]] for i in range(len(q))]
    rows_out += rr
    old = ref.set_index('question_id').loc[list(q)]
    o5 = old[[f'top_{t}' for t in range(1, 6)]].to_numpy()
    n5 = np.array([r[1:] for r in rr])
    print(f'{pool}：和 {os.path.basename(a.ref)} 比，第一名不同 {int((o5[:, 0] != n5[:, 0]).sum())} 題（盤數 1／2／3／5：'
          + '／'.join(str(int(((o5[:, 0] != n5[:, 0]) & (k == kk)).sum())) for kk in KS)
          + f'），前五名有任何不同 {int((o5 != n5).any(1).sum())} 題（共 {len(q)} 題）［{time.time() - T0:.0f} 秒］', flush=True)
new = pd.DataFrame(rows_out, columns=['question_id'] + [f'top_{t}' for t in range(1, 6)])
old = ref[~ref.question_id.isin(new.question_id)]
assert len(old) == 800
sub = pd.concat([old, new], ignore_index=True)
assert len(sub) == 1600 and sub.question_id.is_unique
for pool, pre_ in [('public', 'pub2'), ('private', 'priv2')]:
    part = sub[sub.question_id.str.startswith(pre_ + '_q_')]
    assert len(part) == 400 and part[[f'top_{t}' for t in range(1, 6)]].apply(lambda r: r.str.startswith(pre_ + '_p_').all() and r.is_unique, axis=1).all()
sub.to_csv(a.out, index=False)
same = pd.read_csv(a.out).equals(ref)
print(f'已寫出 {a.out}；和 {os.path.basename(a.ref)} 逐列相同：{same}［{time.time() - T0:.0f} 秒］')
if a.zero and not a.add:
    assert same, '--zero 1 應該和參考提交檔逐列相同'

np.savez(a.out + '.npz', **{f'{p}_{n}': v for p, t in DUMP.items() for n, v in zip(['X', 'k', 'q', 'c'], t)})
print('已存', a.out + '.npz')
if HDDUMP:
    np.savez(a.out + '.hd.npz', **{f'{p}_{n}': v for p, t in HDDUMP.items() for n, v in zip(['HD', 'p0_tau', 'S2pre', 'tk'], t)})
    print('已存', a.out + '.hd.npz')
if E0DUMP:
    np.savez(a.out + '.e0.npz', **{f'{p}_{n}': v for p, t in E0DUMP.items() for n, v in zip(['E0', 'mu_a', 'nb0', 'nw0', 'S2pre', 'tk'], t)})
    print('已存', a.out + '.e0.npz')
