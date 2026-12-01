"""cline28（第六輪，11/21）：第二十八版 b 的開發種子證據（E1、E1b）。只讀分數檔、只印統計量，不用顯示卡。
- 基準 SS＝cline28_ltr_data.py 特徵檔裡每格的 SS；重排 SS'＝cline28_ltr_cv.py --save 存的檔（每池池內 10 折交叉，套回自我測驗的 k=1 格）。
- P1 和 experiments/round4/ltr_review_cv.py 的 p1() 相同（T_k×0.7、bp_groups 60 次、阻尼 0.5、容許 1e-3、λ 0.5／0.5）；
  基準用 fit_tk(SS)、重排用 fit_tk(SS')（同 ltr_review_cv.py 的 tkb、tkn）；題組 J.qsets(種子, 8, "D'")。
- 同一批題組比三個版本：基準、完整重排、各半混合（P＝w·softmax(α·X_重排)＋(1−w)·softmax(α·X_基準)，α 0.730、w 0.5，同 build_mix.py；依 P 計分）。
  第二十七版 b 當時沒有在擬真上驗過混合，這裡補上。
- 「重排」的每種子行、合計行、叢集標準誤、判法行和 ltr_review_cv.py --sim 1 同一套寫法；用第二十六版 h 的特徵檔與 SS' 時，要和
  runs/round4_1120/綜合/own10_dev6.log 第 26～34 行除了［秒］以外逐字相同（回歸核對；那次的基準來自快取，算法相同）。
- 事先登記的門檻（11/21 寫死，跑之前不改）：
  E1（完整重排對新基準，開發種子六個）：平均 ≥ +0.0006（約第二十六版 h 上 +0.00111 的一半多）、至少 5 個種子 > 0、每題 5 盤 ≥ −0.001。
  E1b（各半混合對新基準）：平均 ≥ 0、每題 5 盤 ≥ −0.001（確認混合在擬真上不會比基準差）。
  --accept 1（驗收種子 11221～11226，只准跑一次；建議不跑）：完整重排平均 ≥ +0.0003、至少 4 個種子 > 0。
用法：LTR_THREADS=1 python -I -X utf8 experiments/round6/cline28_eval.py --feat <feat_名稱.npz> --ssn <SSn_名稱.npz> --own <ltr_own10_名稱.npz>
時間（判斷）：約 7 分（第二十六版 h 驗收那次沒有基準快取，全程 503 秒、其中學 106 秒，每種子約 66 秒）；記憶體約 0.5 GB（C_review 同類評分約 0.4 GB）。"""
import ctypes

_K32 = ctypes.windll.kernel32  # 指定型別：64 位元下不指定時 GetCurrentProcess 的 -1 會被截成 32 位元，SetPriorityClass 失敗（錯誤 6）
_K32.GetCurrentProcess.restype = ctypes.c_void_p
_K32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
assert _K32.SetPriorityClass(_K32.GetCurrentProcess(), 0x4000), '無法降低優先順序'
import os

NT = os.environ.get('LTR_THREADS', '1')
for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = NT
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
ACC = [11221, 11222, 11223, 11224, 11225, 11226]
V26H_DEV = 0.00111  # 第二十六版 h 上同一配方的開發種子平均（runs/round4_1120/綜合/own10_dev6.log）
ap = argparse.ArgumentParser()
ap.add_argument('--feat', required=True)
ap.add_argument('--ssn', required=True)
ap.add_argument('--own', required=True)
ap.add_argument('--seeds', default=','.join(map(str, DEV)))
ap.add_argument('--alpha', type=float, default=0.730)
ap.add_argument('--w', type=float, default=0.5)
ap.add_argument('--accept', type=int, default=0)
a = ap.parse_args()
T0 = time.time()
SD = [int(x) for x in a.seeds.split(',')]
if a.accept:
    assert SD == ACC, f'--accept 1 只准 {ACC}'
    mark = os.path.join(os.path.dirname(os.path.abspath(a.ssn)), 'cline28_accept_started.txt')
    assert not os.path.exists(mark), f'驗收種子只准跑一次，{mark} 已經存在'
    with open(mark, 'w', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' 開始跑 11221～11226\n')
else:
    assert all(s in DEV for s in SD), f'只准開發種子 {DEV}（11211～11216 是 N12 的驗收種子）'

with np.load(a.feat) as z:
    SSb = {key: z[f'{C.ks(key)}|SS'].astype(np.float64) for key in C.KEYS}
    TKF = [float(x) for x in z['tk']]
with np.load(a.ssn) as z:
    SSn = {key: z[C.ks(key)].astype(np.float64) for key in C.KEYS}
with np.load(a.own) as z:
    FOLDS, KAP, NTOP = int(z['folds']), [int(x) for x in z['kapply']], int(z['N'])
    assert np.allclose(z['tk'], TKF), '成員檔的 T_k 和特徵檔不同'
nrow = 0
for key in C.KEYS:  # SS' 只能在套用的盤數、每列前 N 名裡和基準不同
    d = SSn[key] != SSb[key]
    if key[2] in KAP:
        assert d.sum(1).max() <= NTOP, f'{C.ks(key)} 有一列改了超過 {NTOP} 位候選'
        nrow += int(d.any(1).sum())
    else:
        assert not d.any(), f'{C.ks(key)} 不在套用的盤數裡，SS\' 應該和基準相同'
tkb, tkn = J.fit_tk(SSb), J.fit_tk(SSn)
assert [tkb[k] for k in J.KS] == TKF, '基準 T_k 和特徵檔存的不同'
print('基準 T_k ' + '／'.join(f'{tkb[k]:.3f}' for k in J.KS) + '；重排 T_k ' + '／'.join(f'{tkn[k]:.3f}' for k in J.KS)
      + f'；SS\' 只在盤數 {KAP} 的格、每列最多前 {NTOP} 名和基準不同（改到 {nrow} 列）；混合 α {a.alpha:g}、w {a.w:g}；種子 {SD}［{time.time() - T0:.0f} 秒］', flush=True)


def p1(M, kk, tk):
    """同 ltr_review_cv.py 的 p1()。"""
    Tb = np.array([tk[int(x)] for x in kk], dtype=np.float64)
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    Lm = M / (Tb * 0.7)[:, None]
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


def sm(Z):
    """同 build_mix.py 的 sm()。"""
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def run_seed(QS):
    """同一批題組算三個版本；每個版本的回傳格式和 J.evaluate 相同（每單位平均, 每題 qscore, 每題 k, 每題單位編號）。"""
    acc = {nm: ({}, [], [], []) for nm in ('基準', '重排', '混合')}
    for (u, Mb, kk, ans), (u2, Mn, kk2, ans2) in zip(J.build_sets(SSb, QS), J.build_sets(SSn, QS)):
        assert u == u2 and np.array_equal(kk, kk2) and np.array_equal(ans, ans2)
        Xb, Xn = p1(Mb, kk, tkb), p1(Mn, kk, tkn)
        for nm, X in (('基準', Xb), ('重排', Xn), ('混合', a.w * sm(a.alpha * Xn) + (1 - a.w) * sm(a.alpha * Xb))):
            s = J.qsc(X, ans)
            pu, aq, ak, au = acc[nm]
            pu.setdefault(u, []).append(s.mean())
            aq.append(s)
            ak.append(kk)
            au.append(np.full(len(s), J.UNITS.index(u)))
    return {nm: ({u: float(np.mean(v)) for u, v in pu.items()}, np.concatenate(aq), np.concatenate(ak), np.concatenate(au))
            for nm, (pu, aq, ak, au) in acc.items()}


CMP = [('重排', '重排', '基準', '基準擬真'), ('各半混合', '混合', '基準', '基準擬真'), ('各半混合對完整重排', '混合', '重排', '重排擬真')]
ROWS = {nm: [] for nm, _, _, _ in CMP}
XS = {nm: [] for nm, _, _, _ in CMP}
CL = []
for sd in SD:
    QS = J.qsets(sd, 8, "D'")
    res = run_seed(QS)
    CL.append(np.concatenate([[J.POOLS.index(u[0]) * 600 + c for c, _ in q] for u, sets in QS.items() for q in sets]))
    for nm, new, old, pfx in CMP:
        label = {'重排': f'重排（種子 {sd}、結構 D\'；每池池內 {FOLDS} 折交叉）',
                 '各半混合': f'各半混合（種子 {sd}；α {a.alpha:g}、w {a.w:g}）',
                 '各半混合對完整重排': f'各半混合對完整重排（種子 {sd}）'}[nm]
        rn, rb = res[new], res[old]
        line, du, t = J.compare(label, rn, rb)
        okA = du.mean() >= 0.001 and (du > 0).sum() >= 5 and t > 2
        print(f'  {pfx} {rb[1].mean():.4f}｜{line}｜原門檻 {"過" if okA else "未過"}［{time.time() - T0:.0f} 秒］', flush=True)
        ROWS[nm].append((du, t, okA, np.array([(rn[1][rn[2] == k] - rb[1][rb[2] == k]).mean() for k in J.KS])))
        XS[nm].append(rn[1] - rb[1])


def total(nm):
    """合計行、叢集標準誤、判法行：寫法同 ltr_review_cv.py 第 406～419 行（「重排」那組的開頭字樣也相同）。"""
    rr = ROWS[nm]
    du = np.stack([r[0] for r in rr])
    pk = np.stack([r[3] for r in rr]).mean(0)
    print(f'{"" if nm == "重排" else nm}合計 {len(rr)} 個種子：平均 {du.mean():+.5f}（public {du[:, :3].mean():+.5f}、private {du[:, 3:].mean():+.5f}）；'
          f'最低種子 {du.mean(1).min():+.4f}；k=1／2／3／5 平均 ' + '／'.join(f'{x:+.4f}' for x in pk)
          + f'；進步單位 {int((du > 0).sum())}／{du.size}；t ' + '／'.join(f'{r[1]:.2f}' for r in rr)
          + f'；原門檻過 {sum(r[2] for r in rr)}／{len(rr)} 個種子')
    x_, cl_ = np.concatenate(XS[nm]), np.concatenate(CL)
    s_, n_ = np.bincount(cl_, weights=x_, minlength=1200), np.bincount(cl_, minlength=1200)
    G_ = int((n_ > 0).sum())
    se_ = np.sqrt(G_ / (G_ - 1) * ((s_ - n_ * x_.mean()) ** 2).sum()) / len(x_)
    print(f'  候選叢集標準誤 {se_:.5f}（{G_} 個叢集＝(池, 正解候選)；逐題平均 {x_.mean():+.5f}，平均／標準誤 {x_.mean() / se_:.2f}）')
    if len(rr) == 6:
        okB = du.mean() >= 0.001 and (du.mean(1) > 0).all() and (du > 0).sum() >= 27 and pk[-1] >= -0.001
        print(f'  判法 A（原門檻，六個種子全過）：{"過" if all(r[2] for r in rr) else "未過"}；判法 B（合計）：{"過" if okB else "未過"}')
    return du, pk


du_r, pk_r = total('重排')
du_m, pk_m = total('各半混合')
total('各半混合對完整重排')
pos_r, pos_m = int((du_r.mean(1) > 0).sum()), int((du_m.mean(1) > 0).sum())
four = [i for i, s in enumerate(SD) if s not in (777, 99)]
rest = f'；沒用來挑第二十七版設定的種子平均 {du_r[four].mean():+.5f}' if four and not a.accept else ''
if a.accept:
    ok1 = du_r.mean() >= 0.0003 and pos_r >= 4
    print(f'E1 驗收（完整重排對新基準，種子 {SD}）：平均 {du_r.mean():+.5f}、正的種子 {pos_r}／{len(SD)} → {"驗收過" if ok1 else "驗收未過"}')
else:
    ok1 = du_r.mean() >= 0.0006 and pos_r >= 5 and pk_r[-1] >= -0.001
    print(f'E1（完整重排對新基準）：平均 {du_r.mean():+.5f}（第二十六版 h 上同配方 +{V26H_DEV:.5f} 的 {du_r.mean() / V26H_DEV:.2f} 倍{rest}）、'
          f'正的種子 {pos_r}／{len(SD)}、每題 5 盤 {pk_r[-1]:+.4f} → {"過" if ok1 else "未過"}')
ok1b = du_m.mean() >= 0 and pk_m[-1] >= -0.001
print(f'E1b（各半混合對新基準）：平均 {du_m.mean():+.5f}、正的種子 {pos_m}／{len(SD)}、每題 5 盤 {pk_m[-1]:+.4f} → {"過" if ok1b else "未過"}')
print(f'完成［{time.time() - T0:.0f} 秒］')
