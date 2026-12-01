"""第五輪 synth：experiments/round4/ft_eval_swap.py 的複本（原檔不動），多一個 --lmset，讓 LM 組可以有任意個成員（例如 18 或 24 個模型）。
--lmset "名稱|@清單檔" 或 "名稱|路徑:成員名,路徑:成員名,..."（可重複，每個是一個設定）：LM 組改成清單裡的成員，照清單順序累加 rz(成員)、
  除以成員數、再 rz，最後 float32 來回一次（和 --swap 的 lm_group 同一套寫法）。清單檔每行一個「路徑:成員名」；路徑不是 C: 開頭時
  視為相對於 runs/。開頭會先確認「原來 24 個成員照原順序」重算的 LM 組和 LM8.npz 逐位元相同。
以下是原檔說明。
第四輪 B2：experiments/round3_1120/v26h_add.py 的複本（原檔不動），多一種比法：「把 LM 組裡的某些成員換掉」。
基準＝第二十六版 h，和 v26h_add.py 完全相同（LM 組讀 runs/levers_night_1117/local/v26f/LM8.npz；PB、NG、Z、pre、T_k 擬合、P1 重排都同一套程式碼）。
--add：同 v26h_add.py（新成分另成一組，加在 rz 裡，γ 自訂），設定名「新版」。
--swap "名稱|舊成員=路徑:新成員[,舊成員=路徑:新成員...]"（可重複，每個是一個設定）：
  LM 組照 runs/levers_night_1117/comp/build_v26f.py 的寫法從 24 個成員重算（lm31～36、lm41～46 的 kgLMT8<模型>w3／w10，
  依 模型→w 的順序累加 rz(成員)、除以 24、再 rz），只把指定的成員換成新檔的新鍵，最後和 LM8.npz 一樣先存成 float32 再轉回 float64；
  其他組都不動。開頭會先確認「一個都不換」時重算的 LM 組和 LM8.npz 逐位元相同。
  新成員檔：npz，鍵「新成員|1500|池|抽樣|k」（kgx_B_plda_tr.py 的輸出就是這個格式）。
--addcfg "名稱|γ:路徑[+路徑]:名稱1,名稱2"（可重複）：和 --add 一樣另成一組，但每個是獨立設定，可以用 --ref 互相配對比（例如微調版 vs 原始同管線）。
--noise 1：--add 的設定另跑同 γ 的純雜訊對照（同 v26h_add.py）；第一個 --addcfg 另跑一個同 γ 的雜訊對照；每個 --swap 設定另跑「換進去的成員改成同形狀的標準常態亂數」的對照（＝把那個模型拿掉、換成雜訊）。
判法 A／B 和 v26h_add.py 相同；每個設定都和基準比。--ref 名稱：另外把每個設定和該設定（配對對照）逐題相減，同樣印判法 A／B。
用法：python -I -X utf8 ft_eval_swap.py --seeds 777,99,4242,2024,31337,8888 \
        --swap "微調換 lm41|kgLMT8lm41w3=C:/路徑/kgx_B_pldatr_ftAT8_w3.npz:kgLMT8ftAw3,kgLMT8lm41w10=C:/路徑/kgx_B_pldatr_ftAT8_w10.npz:kgLMT8ftAw10" \
        [--swap "對照：原始重算|..."] [--add "2:路徑:名稱"] [--noise 1]
不加 --add、--swap 時只算基準（輸出應和 v26h_add.py 只算基準時一模一樣）。只讀分數檔、只印統計量。"""
import ctypes

_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000)  # 低於一般優先順序（11/21 補上）
import argparse
import sys
import time

R3 = 'runs/levers_night_1117/'
sys.path.insert(0, R3 + 'local')
sys.path.insert(0, R3 + 'joint')
import numpy as np

import jlib as J
import vlib as C

ap = argparse.ArgumentParser()
ap.add_argument('--add', action='append', default=[])
ap.add_argument('--swap', action='append', default=[])
ap.add_argument('--addcfg', action='append', default=[])  # 「名稱|γ:路徑[+路徑]:名稱1,名稱2」：每個是獨立設定（可和 --ref 配對比）
ap.add_argument('--seeds', required=True)
ap.add_argument('--struct', default="D'")
ap.add_argument('--noise', type=int, default=0)
ap.add_argument('--ref', default='')  # 某個設定的名稱：其他設定另外和它比（配對對照，例如「原始同管線換 lm41」）
ap.add_argument('--lmset', action='append', default=[])  # 「名稱|@清單檔」或「名稱|路徑:成員名,...」：LM 組整個換成這些成員
a = ap.parse_args()
T0 = time.time()
L5 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11'), ('8', 'b8'), ('14', 'b14')]
K3 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11')]
TK_V26H = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.125}
LMS = [f'lm{t}' for t in [31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46]]
LM_MEMBERS = [(f'tta_full/kgx_B_pldatr_{m}T8_w{w}.npz', f'kgLMT8{m}w{w}') for m in LMS for w in [3, 10]]  # 同 build_v26f.py 的 LM8


def group_of(mats):
    """mats：[{key: 矩陣}] → {key: rz(平均 rz(成員))}。"""
    return {key: C.rz(sum(C.rz(m[key]) for m in mats) / len(mats)) for key in C.KEYS}


def pb_group():
    """PB 組 16 個成員，寫法同 bundle_validate.py 的 pb_group(0)。"""
    mem = [(f'tta_full/kgx_B_pldatr_T8_{Ly}_w{w}.npz', f'kgTST8{x}w{w}') for w in [3, 10] for x, Ly in L5]
    mem += [(f'kgx_B_pldatr_s1_r5k_{Ly}_w{w}.npz', f'kgTSK{x}w{w}') for w in [3, 10] for x, Ly in K3]
    acc = {key: 0.0 for key in C.KEYS}
    for f, nm in mem:
        with np.load(C.R + f) as z:
            for key in C.KEYS:
                acc[key] = acc[key] + C.rz(z[f'{nm}|1500|{C.ks(key)}'])
    return {key: C.rz(acc[key] / len(mem)) for key in C.KEYS}


def load_member(path, nm):
    with np.load(path) as z:
        miss = [C.ks(key) for key in C.KEYS if f'{nm}|1500|{C.ks(key)}' not in z.files]
        assert not miss, f'{path} 的 {nm} 缺 {len(miss)} 個鍵，例如 {miss[:3]}'
        m = {key: np.asarray(z[f'{nm}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
    assert all(v.shape == (600, 600) and np.isfinite(v).all() for v in m.values()), f'{nm} 的形狀或數值有問題'
    return m


def lm_group(swaps, noise_rng=None):
    """swaps：{舊成員名: (路徑, 新成員名)}。照 build_v26f.py 的 group() 累加順序重算 LM 組，最後 float32 來回一次（同 LM8.npz 的存法）。
    noise_rng 不是 None 時，換進去的成員改成標準常態亂數（雜訊對照）。"""
    left = set(swaps) - {nm for _, nm in LM_MEMBERS}
    assert not left, f'這些不是 LM 組的成員：{sorted(left)}'
    acc = {key: 0.0 for key in C.KEYS}
    for f, nm in LM_MEMBERS:
        if nm in swaps:
            m = load_member(*swaps[nm]) if noise_rng is None else {key: noise_rng.standard_normal((600, 600)) for key in C.KEYS}
            for key in C.KEYS:
                acc[key] = acc[key] + C.rz(m[key])
        else:
            with np.load(C.R + f) as z:
                for key in C.KEYS:
                    acc[key] = acc[key] + C.rz(z[f'{nm}|1500|{C.ks(key)}'])
    return {key: C.rz(acc[key] / len(LM_MEMBERS)).astype(np.float32).astype(np.float64) for key in C.KEYS}


def load_group(spec):
    """「γ:路徑[+路徑]:名稱1,名稱2」→ (γ, {key: 組分數}, 名稱)。"""
    g, rest = spec.split(':', 1)
    paths, names = rest.rsplit(':', 1)
    Z_ = {}
    for p in paths.split('+'):
        with np.load(p) as z:
            Z_.update({k: z[k] for k in z.files})
    mats = []
    for nm in names.split(','):
        miss = [C.ks(key) for key in C.KEYS if f'{nm}|1500|{C.ks(key)}' not in Z_]
        assert not miss, f'{nm} 缺 {len(miss)} 個鍵，例如 {miss[:3]}'
        m = {key: np.asarray(Z_[f'{nm}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
        assert all(v.shape == (600, 600) and np.isfinite(v).all() for v in m.values()), f'{nm} 的形狀或數值有問題'
        mats.append(m)
    return float(g), group_of(mats), names


def parse_swap(spec):
    """「名稱|舊=路徑:新,舊=路徑:新」→ (名稱, {舊: (路徑, 新)})。"""
    name, rest = spec.split('|', 1)
    out = {}
    for item in rest.split(','):
        old, pn = item.split('=', 1)
        p, new = pn.rsplit(':', 1)
        out[old.strip()] = (p.strip(), new.strip())
    return name, out


def parse_lmset(spec):
    """「名稱|@清單檔」或「名稱|路徑:成員名,...」→ (名稱, [(絕對路徑, 成員名)])。"""
    name, rest = spec.split('|', 1)
    items = open(rest[1:], encoding='utf-8').read().split() if rest.startswith('@') else rest.split(',')
    out = []
    for it in filter(None, (s.strip() for s in items)):
        p, nm = it.rsplit(':', 1)
        out.append((p if (p[:2].upper() == 'C:' or p.startswith(C.R)) else C.R + p, nm))
    assert out, f'{name} 的成員清單是空的'
    return name, out


def lm_group_list(members):
    """members：[(絕對路徑, 成員名)]。照清單順序累加 rz(成員)、除以成員數、再 rz，最後 float32 來回一次（同 lm_group 的寫法）。"""
    acc = {key: 0.0 for key in C.KEYS}
    for p, nm in members:
        m = load_member(p, nm)
        for key in C.KEYS:
            acc[key] = acc[key] + C.rz(m[key])
    return {key: C.rz(acc[key] / len(members)).astype(np.float32).astype(np.float64) for key in C.KEYS}


pre, _, LM, Z = C.load_base()
PB = pb_group()
H = {}
for f in ['nb/NT8_public.npz', 'nb/NT8_private.npz']:
    with np.load(R3 + 'local/' + f) as z:
        H.update({k: z[k] for k in z.files if k.split('|')[0] in {'NT8LN5', 'NT8LN20'}})
NG = {key: C.rz((C.rz(H[f'NT8LN5|1500|{C.ks(key)}']) + C.rz(H[f'NT8LN20|1500|{C.ks(key)}'])) / 2) for key in C.KEYS}
del H
EX = [load_group(s) for s in a.add]
SW = [parse_swap(s) for s in a.swap]
AC = [(s.split('|', 1)[0], load_group(s.split('|', 1)[1])) for s in a.addcfg]
if SW:
    LM0 = lm_group({})
    same = all(np.array_equal(LM0[key], LM[key]) for key in C.KEYS)
    print(f'LM 組重算（一個都不換）vs LM8.npz：逐位元相同 {same}；最大差 {max(float(np.abs(LM0[key] - LM[key]).max()) for key in C.KEYS):.2e}', flush=True)
    assert same, '重算的 LM 組和 LM8.npz 不同，換成員的比法不能用'
    del LM0
LS = [parse_lmset(s) for s in a.lmset]
if LS:
    LM0 = lm_group_list([(C.R + f, nm) for f, nm in LM_MEMBERS])
    same = all(np.array_equal(LM0[key], LM[key]) for key in C.KEYS)
    print(f'LM 組用清單寫法重算（原 24 個成員、原順序）vs LM8.npz：逐位元相同 {same}；'
          f'最大差 {max(float(np.abs(LM0[key] - LM[key]).max()) for key in C.KEYS):.2e}', flush=True)
    assert same, '清單寫法重算的 LM 組和 LM8.npz 不同，--lmset 不能用'
    del LM0


def fuse(extra, lm=None):
    lm = LM if lm is None else lm
    return {key: C.rz(pre[key] + C.W_PB * PB[key] + C.W_LM * lm[key] + 2.0 * NG[key]
                      + sum(g * X[key] for g, X, _ in extra)) + C.Z_W * Z[key] for key in C.KEYS}


SSb = fuse([])
tkb = J.fit_tk(SSb)
assert all(abs(tkb[k] - TK_V26H[k]) < 0.002 for k in J.KS), f'基準 T_k {tkb} 和第二十六版 h 不同'
print('基準＝第二十六版 h，T_k ' + '／'.join(f'{tkb[k]:.3f}' for k in J.KS) + f'；結構 {a.struct}［{time.time() - T0:.0f} 秒］', flush=True)
for g, X, nm in EX:
    P = C.plain(X)
    cor = np.mean([np.corrcoef(X[key].ravel(), SSb[key].ravel())[0, 1] for key in C.KEYS])
    print(f'新成分組 {nm}（γ{g:g}）：單獨分數 {C.plain_mean(P):.4f}（k=1／2／3／5 '
          + '／'.join(f'{C.plain_mean(P, k):.4f}' for k in J.KS) + f'），和基準總分的相關 {cor:.3f}', flush=True)
CFG = []
if EX:
    SSn = fuse(EX)
    CFG.append(('新版', SSn, J.fit_tk(SSn)))
    if a.noise:
        rng = np.random.default_rng(20261120)
        NZ = [(g, {key: C.rz(rng.standard_normal((600, 600))) for key in C.KEYS}, '雜訊') for g, _, _ in EX]
        SSz = fuse(NZ)
        CFG.append(('雜訊對照', SSz, J.fit_tk(SSz)))
for name, (g, X, nms) in AC:
    P = C.plain(X)
    cor = np.mean([np.corrcoef(X[key].ravel(), SSb[key].ravel())[0, 1] for key in C.KEYS])
    print(f'［{name}］另成一組 {nms}（γ{g:g}）：單獨分數 {C.plain_mean(P):.4f}（k=1／2／3／5 '
          + '／'.join(f'{C.plain_mean(P, k):.4f}' for k in J.KS) + f'），和基準總分的相關 {cor:.3f}', flush=True)
    SSa = fuse([(g, X, nms)])
    CFG.append((name, SSa, J.fit_tk(SSa)))
    if a.noise and name == AC[0][0]:  # 同 γ 的雜訊對照只跑一次（各 --addcfg 的 γ 相同時結果也相同）
        rng = np.random.default_rng(20261120)
        SSz = fuse([(g, {key: C.rz(rng.standard_normal((600, 600))) for key in C.KEYS}, '雜訊')])
        CFG.append((name + '（雜訊對照）', SSz, J.fit_tk(SSz)))
F_OF = {nm: f for f, nm in LM_MEMBERS}
for name, sw in SW:
    for old, (p, new) in sw.items():
        assert old in F_OF, f'{old} 不是 LM 組的成員'
        with np.load(C.R + F_OF[old]) as z:
            m_old = {key: np.asarray(z[f'{old}|1500|{C.ks(key)}'], dtype=np.float64) for key in C.KEYS}
        m_new = load_member(p, new)
        Po, Pn = C.plain(m_old), C.plain(m_new)
        cor = np.mean([np.corrcoef(m_old[key].ravel(), m_new[key].ravel())[0, 1] for key in C.KEYS])
        print(f'［{name}］{old} → {new}：單獨 {C.plain_mean(Po):.4f} → {C.plain_mean(Pn):.4f}（k=1／2／3／5 '
              + '／'.join(f'{C.plain_mean(Pn, k):.4f}' for k in J.KS) + f'）；新舊分數相關 {cor:.4f}', flush=True)
    LMs = lm_group(sw)
    cor = np.mean([np.corrcoef(LMs[key].ravel(), LM[key].ravel())[0, 1] for key in C.KEYS])
    SSs = fuse([], LMs)
    CFG.append((name, SSs, J.fit_tk(SSs)))
    print(f'［{name}］換了 {len(sw)} 個成員；新 LM 組和原 LM 組的相關 {cor:.6f}', flush=True)
    if a.noise:
        SSz = fuse([], lm_group(sw, np.random.default_rng(20261120)))
        CFG.append((name + '（雜訊對照）', SSz, J.fit_tk(SSz)))
for name, mem in LS:
    LMs = lm_group_list(mem)
    cor = np.mean([np.corrcoef(LMs[key].ravel(), LM[key].ravel())[0, 1] for key in C.KEYS])
    SSs = fuse([], LMs)
    CFG.append((name, SSs, J.fit_tk(SSs)))
    print(f'［{name}］LM 組 {len(mem)} 個成員（不同的 {len(set(nm for _, nm in mem))} 個）；新 LM 組和原 LM 組的相關 {cor:.6f}', flush=True)
for nm, _, tk in CFG:
    print(f'{nm} T_k ' + '／'.join(f'{tk[k]:.3f}' for k in J.KS), flush=True)
del pre, PB, LM, Z, NG


def p1(M, kk, tk):
    Tb = np.array([tk[int(x)] for x in kk], dtype=np.float64)
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    Lm = M / (Tb * 0.7)[:, None]
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


assert not a.ref or a.ref in [nm for nm, _, _ in CFG], f'--ref {a.ref} 不是任何一個設定的名稱'
rows = {nm: [] for nm, _, _ in CFG}
rows_ref = {nm: [] for nm, _, _ in CFG if a.ref and nm != a.ref}
for sd in [int(x) for x in a.seeds.split(',')]:
    QS = J.qsets(sd, 8, a.struct)
    rb = J.evaluate(J.build_sets(SSb, QS), lambda M, kk: p1(M, kk, tkb))
    print(f'種子 {sd} 基準擬真 {rb[1].mean():.4f}［{time.time() - T0:.0f} 秒］', flush=True)
    RN = {}
    for nm, SS, tk in CFG:
        rn = RN[nm] = J.evaluate(J.build_sets(SS, QS), lambda M, kk: p1(M, kk, tk))
        line, du, t = J.compare(f'{nm}（種子 {sd}）', rn, rb)
        okA = du.mean() >= 0.001 and (du > 0).sum() >= 5 and t > 2
        print(f'  {line}｜原門檻 {"過" if okA else "未過"}［{time.time() - T0:.0f} 秒］', flush=True)
        rows[nm].append((du, t, okA, np.array([(rn[1][rn[2] == k] - rb[1][rb[2] == k]).mean() for k in J.KS])))
    for nm in rows_ref:  # 和配對對照比（同一組題目，所以可以直接逐題相減）
        line, du, t = J.compare(f'{nm} 對「{a.ref}」（種子 {sd}）', RN[nm], RN[a.ref])
        okA = du.mean() >= 0.001 and (du > 0).sum() >= 5 and t > 2
        print(f'  {line}｜原門檻 {"過" if okA else "未過"}', flush=True)
        rows_ref[nm].append((du, t, okA, np.array([(RN[nm][1][RN[nm][2] == k] - RN[a.ref][1][RN[a.ref][2] == k]).mean() for k in J.KS])))
for nm, rr in list(rows.items()) + [(f'{nm} 對「{a.ref}」', rr) for nm, rr in rows_ref.items()]:
    du = np.stack([r[0] for r in rr])
    pk = np.stack([r[3] for r in rr]).mean(0)
    print(f'{nm}，{len(rr)} 個種子：平均 {du.mean():+.5f}（public {du[:, :3].mean():+.5f}、private {du[:, 3:].mean():+.5f}）；'
          f'最低種子 {du.mean(1).min():+.4f}；k=1／2／3／5 平均 ' + '／'.join(f'{x:+.4f}' for x in pk)
          + f'；進步單位 {int((du > 0).sum())}／{du.size}；原門檻過 {sum(r[2] for r in rr)}／{len(rr)} 個種子')
    if a.struct == "D'" and len(rr) == 6:
        okB = du.mean() >= 0.001 and (du.mean(1) > 0).all() and (du > 0).sum() >= 27 and pk[-1] >= -0.001
        print(f'  判法 A（原門檻，六個種子全過）：{"過" if all(r[2] for r in rr) else "未過"}；判法 B（合計）：{"過" if okB else "未過"}')
print(f'完成［{time.time() - T0:.0f} 秒］')
