"""把第二十六版 f 拆成成分存到 comp/（float32，鍵 p|d|k），只讀 .：
  pre_fix＝B16＋8·O＋12·E17＋2.5·sg＋1.5·短段＋4·KG＋12·AD＋2.5·JS（各組取自 big_levers 的 comp_v26d.npz，組內成員和 v26f 相同）
  Z、PB8（16 個成員：1 段 5 層八方向 w3/w10＋5 級 3 層 w3/w10）、LM8（lm31～36、lm41～46 八方向 w3/w10，24 個）
  以及每個模型自己的成分 m_<名稱>＝rz(平均(rz(w3), rz(w10)))，供相關與疊加分析用。
用法：python -I -X utf8 build_v26f.py [all|base|models]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clib as C

os.makedirs(C.CD, exist_ok=True)
what = sys.argv[1] if len(sys.argv) > 1 else 'all'


def save(name, D):
    np.savez(C.CD + name + '.npz', **{C.ks(key): D[key].astype(np.float32) for key in C.KEYS})


def group(members):
    """members：[(檔, 鍵名), ...] → rz(平均 rz(成員))。"""
    acc = {key: 0.0 for key in C.KEYS}
    for f, nm in members:
        with np.load(C.R + f) as z:
            for key in C.KEYS:
                acc[key] = acc[key] + C.rz(z[f'{nm}|1500|{C.ks(key)}'])
    return {key: C.rz(acc[key] / len(members)) for key in C.KEYS}


L5 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11'), ('8', 'b8'), ('14', 'b14')]
K3 = [('F', 'trunkfinal'), ('5', 'b5'), ('11', 'b11')]
LMS = [f'lm{t}' for t in [31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46]]
if what in ('all', 'base'):
    with np.load(C.V26D) as z:
        pre = {}
        for key in C.KEYS:
            s = z[f'B16|{C.ks(key)}'].astype(np.float64) + C.O_W * z[f'O|{C.ks(key)}'].astype(np.float64)
            for g, w in C.W_FIX.items():
                s = s + w * z[f'{g}|{C.ks(key)}'].astype(np.float64)
            pre[key] = s
        save('pre_fix', pre)
        save('Z', {key: z[f'Z|{C.ks(key)}'].astype(np.float64) for key in C.KEYS})
        for g in ['B16', 'O', 'E17', 'sg', '短段', 'KG', 'AD', 'JS']:
            save('g_' + g, {key: z[f'{g}|{C.ks(key)}'].astype(np.float64) for key in C.KEYS})
    del pre
    pb = [(f'tta_full/kgx_B_pldatr_T8_{L}_w{w}.npz', f'kgTST8{x}w{w}') for w in [3, 10] for x, L in L5]
    pb += [(f'kgx_B_pldatr_s1_r5k_{L}_w{w}.npz', f'kgTSK{x}w{w}') for w in [3, 10] for x, L in K3]
    save('PB8', group(pb))
    save('LM8', group([(f'tta_full/kgx_B_pldatr_{m}T8_w{w}.npz', f'kgLMT8{m}w{w}') for m in LMS for w in [3, 10]]))
    print(f'基本成分完成 {C.time.time() - C.T0:.0f} 秒', flush=True)
if what in ('all', 'models'):
    M = {}
    for m in LMS:
        M[f'T8{m}'] = [(f'tta_full/kgx_B_pldatr_{m}T8_w{w}.npz', f'kgLMT8{m}w{w}') for w in [3, 10]]
        M[m] = [(f'lm/kgx_B_pldatr_{m}_w{w}.npz', f'kgLM{m}w{w}') for w in [3, 10]]
    for m in ['lm1', 'lm2', 'lm4', 'lm5', 'lm6', 'lm11', 'lm12', 'lm21L', 'lm22L', 'lm21X', 'lm21H9', 'lm21E9', 'lmD1', 'lmP1', 'lmT1', 'lmQ1', 'lmS1', 'lm31Y']:
        M[m] = [(f'lm/kgx_B_pldatr_{m}_w{w}.npz', f'kgLM{m}w{w}') for w in [3, 10]]
    for x, L in L5:
        M[f'PBT8{x}'] = [(f'tta_full/kgx_B_pldatr_T8_{L}_w{w}.npz', f'kgTST8{x}w{w}') for w in [3, 10]]
        M[f'PB1{x}'] = [(f'kgx_B_pldatr_s1_{L}_w{w}.npz', f'kgTS{x}w{w}') for w in [3, 10]]
    for x, L in K3:
        M[f'PBK{x}'] = [(f'kgx_B_pldatr_s1_r5k_{L}_w{w}.npz', f'kgTSK{x}w{w}') for w in [3, 10]]
    for name, mem in M.items():
        if os.path.exists(C.CD + f'm_{name}.npz'):
            continue
        save(f'm_{name}', group(mem))
        print(name, f'{C.time.time() - C.T0:.0f} 秒', flush=True)
print('完成', f'{C.time.time() - C.T0:.0f} 秒')
