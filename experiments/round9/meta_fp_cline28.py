"""第九輪：把新成員接回第二十八版 b（N24 的兩路各半混合）在開發種子上驗（第八輪 design.md 4.5／5.2 的 GA）。只讀分數檔、只印統計量。
做法（R3）：新成員只在指定的 k 加，加在 P1 之前，基準 S 與重排 S2 同時加同一個改變量；LTR 成員、T_k、α、w 都固定。
  1. 照 synth_eval_choice.py 重算基準的合成分數 SS（pre＋40·PB＋75·LM(N24)＋2·NG 取 rz，再加 Z_W·Z），先核對和 cline28 特徵檔的 SS 相同。
  2. SS_新 = 同一式子在 rz 裡面多加 γ·kw[k]·rz(成員)；Δ = SS_新 − SS。
  3. 基準路 S_新 = SS + Δ；重排路 S2_新 = SS' + Δ（SS' 是 cline28_ltr_cv.py 存的重排分數）。
  4. T_k 固定用第二十八版 b 的（基準 fit_tk(SS)、重排 fit_tk(SS')）；另印「T_k 重新擬合」只供參考。
  5. 同一批題組（J.qsets(種子, 8, "D'")）算新舊兩個混合版（P＝w·softmax(α·P1(S2))＋(1−w)·softmax(α·P1(S))），逐題相減。
GA 門檻（design.md 5.2，事先登記）：配對平均 ≥ +0.0003、至少 5／6 個種子 > 0、兩池都 > 0、每題 5 盤 ≥ −0.001。
用法：python -I -X utf8 experiments/round9/meta_fp_cline28.py --member 成員.npz:名稱 --gammas 8 [--kw 1:1,2:0,3:0,5:0] [--seeds ...]
"""
import ctypes

_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000)
import os

for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = '1'
import argparse
import sys
import time

R3 = 'runs/levers_night_1117/'
sys.path.insert(0, R3 + 'local')
sys.path.insert(0, R3 + 'joint')
import numpy as np

import jlib as J
import vlib as C

DEV = [777, 99, 4242, 2024, 31337, 8888]
SEL = [1001, 1002, 1003, 1004, 1005, 1006]  # 03:0x 加：挑版種子（只用來在過 GA 的版本間挑）
ACC = [11251, 11252, 11253, 11254, 11255, 11256]  # 驗收種子：只准 --accept 1 跑一次
N24 = 'runs/round6_1121/cline28/N24/'
ap = argparse.ArgumentParser()
ap.add_argument('--member', default='')  # 路徑:成員名（空白＝只比 --pipe）
ap.add_argument('--member2', default='')  # 路徑:成員名：第二名版本（同 γ、同接法），另印「第一個成員−第二名」逐種子成對差（診斷）
ap.add_argument('--gamma2', type=float, default=0.0)  # Codex 第六輪：第二名版本自己的 γ（0＝沿用 --gammas 第一個）
ap.add_argument('--accept', type=int, default=0)  # 1＝驗收種子 11251～11256，只准跑一次（留標記檔）
ap.add_argument('--pipe', action='append', default=[])  # 「名稱|特徵檔|SS' 檔」：整條管線重跑（新成員放進基準後重學 LTR）的兩路分數，直接和第二十八版 b 配對；T_k 用該管線自己擬合的（或 --pipe_tk）
ap.add_argument('--pipe_tk', default='')  # 「基準 T_k|重排 T_k」三位小數，空白＝fit_tk 原始精度
ap.add_argument('--gammas', default='8')  # 逗號分隔；第一個是判定用的，其他只記錄
ap.add_argument('--kw', default='1:1,2:0,3:0,5:0')
ap.add_argument('--seeds', default=','.join(map(str, DEV)))
ap.add_argument('--feat', default=N24 + 'feat_N24.npz')
ap.add_argument('--ssn', default=N24 + 'SSn_N24.npz')
ap.add_argument('--lmset', default=N24 + 'lmset_N24.txt')
ap.add_argument('--alpha', type=float, default=0.730)
ap.add_argument('--w', type=float, default=0.5)
ap.add_argument('--routes', default='both')  # 逗號分隔：both＝兩路都加 Δ（R3，判定用）、base＝只加基準路、rr＝只加重排路（後兩者是診斷）
ap.add_argument('--refit', type=int, default=1)  # 1＝第一個 γ 另跑「T_k 重新擬合」參考
ap.add_argument('--tkfix', default='')  # Codex 第四輪：「基準 T_k|重排 T_k」，例如 0.198,0.140,0.123,0.127|0.196,0.140,0.123,0.127（正式流程的三位小數）；空白＝fit_tk 原始精度（同 cline28_eval.py）
a = ap.parse_args()
T0 = time.time()
SD = [int(x) for x in a.seeds.split(',')]
if a.accept:
    assert SD == ACC, f'--accept 1 只准 {ACC}'
    _mark = 'runs/round9_1122/meta_fp/accept_started.txt'
    assert not os.path.exists(_mark), f'驗收種子只准跑一次，{_mark} 已經存在'
    with open(_mark, 'w', encoding='utf-8') as _f:
        _f.write(time.strftime('%Y-%m-%d %H:%M:%S') + f' 開始跑 {ACC}；--member {a.member}；--gammas {a.gammas}；--member2 {a.member2}；--gamma2 {a.gamma2}；--tkfix {a.tkfix}' + chr(10))
else:
    assert all(s in DEV + SEL for s in SD), f'只准開發種子 {DEV} 與挑版種子 {SEL}'
KW = {int(x.split(':')[0]): float(x.split(':')[1]) for x in a.kw.split(',')}
assert sorted(KW) == J.KS
GAM = [float(x) for x in a.gammas.split(',')]

# ---- 1. 重算基準 SS（寫法同 synth_eval_choice.py 的 pb_group、lm_group_list、NG、fuse）----
L5 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11'), ('8', 'b8'), ('14', 'b14')]
K3 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11')]


def load_member(path, nm):
    with np.load(path) as z:
        m = {key: np.asarray(z[f'{nm}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
    assert all(v.shape == (600, 600) and np.isfinite(v).all() for v in m.values()), f'{nm} 的形狀或數值有問題'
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
LM, nlm = lm_group_list(a.lmset)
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
with np.load(a.feat) as z:
    SSb = {key: z[f'{C.ks(key)}|SS'].astype(np.float64) for key in C.KEYS}
    TKF = [float(x) for x in z['tk']]
with np.load(a.ssn) as z:
    SSn = {key: z[C.ks(key)].astype(np.float64) for key in C.KEYS}
dmax = max(np.abs(SSr[key] - SSb[key]).max() for key in C.KEYS)
print(f'LM 組 {nlm} 個成員；重算的基準 SS 和 cline28 特徵檔最大差 {dmax:.2e}［{time.time() - T0:.0f} 秒］', flush=True)
assert dmax < 1e-5, '重算的基準和第二十八版 b 的特徵檔不同，不能接'
tkb, tkn = J.fit_tk(SSb), J.fit_tk(SSn)
assert [tkb[k] for k in J.KS] == TKF
if a.tkfix:
    tkb, tkn = [dict(zip(J.KS, [float(x) for x in s_.split(',')])) for s_ in a.tkfix.split('|')]
print('固定 T_k：基準 ' + '／'.join(f'{tkb[k]:.10g}' for k in J.KS) + '；重排 ' + '／'.join(f'{tkn[k]:.10g}' for k in J.KS), flush=True)

if a.member:
    mp, mn = a.member.rsplit(':', 1)
    m = load_member(mp, mn)
    X = {key: C.rz(C.rz(m[key]) / 1) for key in C.KEYS}  # 同 synth_eval_choice.py 的 group_of（單一成員）
    del m
else:
    GAM, mn = [], '（無）'


def p1(M, kk, tk):
    Tb = np.array([tk[int(x)] for x in kk], dtype=np.float64)
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    Lm = M / (Tb * 0.7)[:, None]
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


def sm(Zm):
    Zm = Zm - Zm.max(1, keepdims=True)
    E = np.exp(Zm)
    return E / E.sum(1, keepdims=True)


def mix_scores(S1, S2, QS, t1, t2):
    """回傳每題 qscore、k、池（0 public／1 private），以及只看基準路的 qscore。"""
    q, qb, qr, kk_, pl = [], [], [], [], []
    for (u, Mb, kk, ans), (u2, Mn, kk2, ans2) in zip(J.build_sets(S1, QS), J.build_sets(S2, QS)):
        assert u == u2 and np.array_equal(kk, kk2) and np.array_equal(ans, ans2)
        Xb, Xn = p1(Mb, kk, t1), p1(Mn, kk, t2)
        q.append(J.qsc(a.w * sm(a.alpha * Xn) + (1 - a.w) * sm(a.alpha * Xb), ans))
        qb.append(J.qsc(Xb, ans))
        qr.append(J.qsc(Xn, ans))
        kk_.append(kk)
        pl.append(np.full(len(kk), J.POOLS.index(u[0])))
    return np.concatenate(q), np.concatenate(qb), np.concatenate(kk_), np.concatenate(pl), np.concatenate(qr)


CFG = []
for g in GAM:
    SSg = fuse(g, X)
    D = {key: SSg[key] - SSr[key] for key in C.KEYS}
    S1 = {key: SSb[key] + D[key] for key in C.KEYS}
    S2 = {key: SSn[key] + D[key] for key in C.KEYS}
    for rt in a.routes.split(','):
        if rt == 'both':
            CFG.append((f'γ{g:g} 固定 T_k', S1, S2, tkb, tkn))
        elif rt == 'base':
            CFG.append((f'γ{g:g} 固定 T_k 只加基準路', S1, SSn, tkb, tkn))
        elif rt == 'rr':
            CFG.append((f'γ{g:g} 固定 T_k 只加重排路', SSb, S2, tkb, tkn))
    if g == GAM[0] and a.refit:
        CFG.append((f'γ{g:g} T_k 重新擬合（參考）', S1, S2, J.fit_tk(S1), J.fit_tk(S2)))
    del SSg, D
if a.member2:
    mp2, mn2 = a.member2.rsplit(':', 1)
    m2 = load_member(mp2, mn2)
    X2 = {key: C.rz(C.rz(m2[key]) / 1) for key in C.KEYS}
    del m2
    G2 = a.gamma2 if a.gamma2 > 0 else GAM[0]
    SSg = fuse(G2, X2)
    D = {key: SSg[key] - SSr[key] for key in C.KEYS}
    CFG.append((f'第二名 {mn2} γ{G2:g} 固定 T_k', {key: SSb[key] + D[key] for key in C.KEYS}, {key: SSn[key] + D[key] for key in C.KEYS}, tkb, tkn))
    del SSg, D, X2
for spec in a.pipe:
    pn, pf, ps = spec.split('|')
    with np.load(pf) as z:
        P1_ = {key: z[f'{C.ks(key)}|SS'].astype(np.float64) for key in C.KEYS}
    with np.load(ps) as z:
        P2_ = {key: z[C.ks(key)].astype(np.float64) for key in C.KEYS}
    if a.pipe_tk:
        t1_, t2_ = [dict(zip(J.KS, [float(x) for x in s_.split(',')])) for s_ in a.pipe_tk.split('|')]
    else:
        t1_, t2_ = J.fit_tk(P1_), J.fit_tk(P2_)
    print(f'管線 {pn}：基準 T_k ' + '／'.join(f'{t1_[k]:.10g}' for k in J.KS) + '；重排 T_k ' + '／'.join(f'{t2_[k]:.10g}' for k in J.KS), flush=True)
    CFG.append((f'管線 {pn}', P1_, P2_, t1_, t2_))
print(f'設定：{[c[0] for c in CFG]}；新成員 {mn} 每 k 倍數 {KW}［{time.time() - T0:.0f} 秒］', flush=True)

RES = {c[0]: [] for c in CFG}
for sd in SD:
    QS = J.qsets(sd, 8, "D'")
    q0, qb0, kk, pl, qr0 = mix_scores(SSb, SSn, QS, tkb, tkn)
    for nm, S1, S2, t1, t2 in CFG:
        q1, qb1, _, _, qr1 = mix_scores(S1, S2, QS, t1, t2)
        d, db, dr = q1 - q0, qb1 - qb0, qr1 - qr0
        RES[nm].append((d.mean(), [d[pl == i].mean() for i in (0, 1)], [d[kk == k].mean() for k in J.KS], db.mean(), [d[(pl == i) & (kk == 1)].mean() for i in (0, 1)], dr.mean()))
        print(f'  種子 {sd}｜{nm}：混合版配對 {d.mean():+.5f}（public {d[pl == 0].mean():+.5f}、private {d[pl == 1].mean():+.5f}；k=1 '
              + '／'.join(f'{d[(pl == i) & (kk == 1)].mean():+.4f}' for i in (0, 1)) + f'）；只看基準路 {db.mean():+.5f}、只看重排路 {dr.mean():+.5f}；第二十八版 b 混合 {q0.mean():.4f}［{time.time() - T0:.0f} 秒］', flush=True)

print('\n== 合計（逐種子配對：新混合版 − 第二十八版 b 混合版）')
for nm, *_ in CFG:
    r = RES[nm]
    dm = np.array([x[0] for x in r])
    dp = np.array([x[1] for x in r])
    dk = np.array([x[2] for x in r]).mean(0)
    db = np.array([x[3] for x in r])
    dr = np.array([x[5] for x in r])
    print(f'  {nm}：平均 {dm.mean():+.5f}，每種子 ' + '／'.join(f'{v:+.5f}' for v in dm) + f'，正的種子 {int((dm > 0).sum())}／{len(dm)}；'
          f'public {dp[:, 0].mean():+.5f}、private {dp[:, 1].mean():+.5f}；k=1／2／3／5 ' + '／'.join(f'{v:+.4f}' for v in dk)
          + f'；只看基準路 {db.mean():+.5f}、只看重排路 {dr.mean():+.5f}（每種子 ' + '／'.join(f'{v:+.5f}' for v in dr) + '）')
nm = CFG[0][0]
r = RES[nm]
dm = np.array([x[0] for x in r])
dp = np.array([x[1] for x in r])
dk = np.array([x[2] for x in r]).mean(0)
ok = dm.mean() >= 0.0003 and (dm > 0).sum() >= 5 and (dp.mean(0) > 0).all() and dk[-1] >= -0.001
if SD == DEV:  # GA 只用原 6 個開發種子判
    print(f'GA（{nm}）：平均 {dm.mean():+.5f}（≥ +0.0003？）、正的種子 {int((dm > 0).sum())}／6（≥ 5？）、兩池 {dp[:, 0].mean():+.5f}／{dp[:, 1].mean():+.5f}（都 > 0？）、'
          f'每題 5 盤 {dk[-1]:+.4f}（≥ −0.001？）→ {"過" if ok else "未過"}')
if a.member2:
    d1 = np.array([r_[0] for r_ in RES[CFG[0][0]]])
    d2 = np.array([r_[0] for r_ in RES[CFG[-1][0]]])
    dd = d1 - d2
    print(f'成對診斷（{CFG[0][0]} − {CFG[-1][0]}）：平均 {dd.mean():+.5f}，每種子 ' + '／'.join(f'{v:+.5f}' for v in dd) + f'，正的種子 {int((dd > 0).sum())}／{len(dd)}')
if a.accept:
    ok_acc = dm.mean() > 0.0001 and (dm > 0).sum() >= 4
    print(f'驗收（{nm}，種子 {ACC}）：混合版對第二十八版 b 配對平均 {dm.mean():+.5f}（> +0.0001？）、正的種子 {int((dm > 0).sum())}／6（≥ 4？）→ {"驗收過" if ok_acc else "驗收未過"}')
print(f'完成［{time.time() - T0:.0f} 秒］')
