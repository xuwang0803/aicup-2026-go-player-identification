"""第十一輪主對話：合計 r11_hd_eval.py 的每種子結果，照「HD 事先登記」判定 G1 挑版、選 β、G2 驗收。只印統計量。
用法：python -I -X utf8 r11_hd_agg.py --mode sel --betas -0.5,-1 --files a.json,b.json,c.json --out 檔.txt
      python -I -X utf8 r11_hd_agg.py --mode acc --betas -0.5,-1 --main -0.5 --files p1.json,p2.json,p3.json --out 檔.txt"""
import argparse
import json

import numpy as np

SEL = [1101, 1102, 1103, 1104, 1105, 1106]
ACC = [21261, 21262, 21263, 21264, 21265, 21266]
ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['sel', 'acc'])
ap.add_argument('--betas', required=True)  # 兩個，先放 |β| 小的
ap.add_argument('--files', required=True)
ap.add_argument('--main', type=float, default=0.0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
BETAS = [float(x) for x in a.betas.split(',')]
assert len(BETAS) == 2 and abs(BETAS[0]) < abs(BETAS[1])
R = {}
for f in a.files.split(','):
    d = json.load(open(f, encoding='utf-8'))
    assert bool(d['accept']) == (a.mode == 'acc'), f'{f} 的種子類別不對'
    assert d['betas'] == BETAS, f'{f} 的 β 不同'
    for r in d['seeds']:
        assert r['seed'] not in R, f'種子 {r["seed"]} 重複'
        R[r['seed']] = r
SD = SEL if a.mode == 'sel' else ACC
assert sorted(R) == SD, f'種子不齊：{sorted(R)}'
L = []


def summ(b):
    k = f'HD{b:+g}'
    dm = np.array([R[s][k]['mean'] for s in SD])
    dp = np.array([[R[s][k]['public'], R[s][k]['private']] for s in SD])
    dk = np.array([R[s][k]['k'] for s in SD]).mean(0)
    return dm, dp, dk


res = {}
for b in BETAS:
    dm, dp, dk = summ(b)
    ok = dm.mean() >= 0.0003 and (dm > 0).sum() >= 5 and (dp.mean(0) > 0).all() and dk[-1] >= -0.001
    res[b] = (dm, dp, dk, ok)
    L.append(f'HD β{b:+g} − E0 β2（種子 {SD}）：平均 {dm.mean():+.5f}，每種子 ' + '／'.join(f'{v:+.5f}' for v in dm)
             + f'，正的 {int((dm > 0).sum())}／6；public {dp[:, 0].mean():+.5f}（正 {int((dp[:, 0] > 0).sum())}／6）、private {dp[:, 1].mean():+.5f}（正 {int((dp[:, 1] > 0).sum())}／6）；k=1／2／3／5 '
             + '／'.join(f'{v:+.5f}' for v in dk) + '；改變的題 ' + '／'.join(str(R[s][f'HD{b:+g}']['changed']) for s in SD))
    if a.mode == 'sel':
        L.append(f'  G1 門檻（平均 ≥ +0.0003、≥ 5／6 為正、兩池 > 0、k=5 ≥ −0.001）→ {"過" if ok else "未過"}')
dd = res[BETAS[1]][0] - res[BETAS[0]][0]
L.append(f'β{BETAS[1]:+g} − β{BETAS[0]:+g}：平均 {dd.mean():+.5f}，每種子 ' + '／'.join(f'{v:+.5f}' for v in dd) + f'，正的 {int((dd > 0).sum())}／6')
if a.mode == 'sel':
    p0, p1 = res[BETAS[0]][3], res[BETAS[1]][3]
    if p0 and p1:
        pick = BETAS[1] if (dd.mean() >= 0.0002 and (dd > 0).sum() >= 4) else BETAS[0]
    elif p0 or p1:
        pick = BETAS[0] if p0 else BETAS[1]
    else:
        pick = None
    L.append(f'選 β（兩個都過時，β{BETAS[1]:+g} − β{BETAS[0]:+g} 平均 ≥ +0.0002 且 ≥ 4／6 為正才選 β{BETAS[1]:+g}）：'
             + (f'選 β{pick:+g}' if pick is not None else '兩個都沒過，停，維持 E0 β2'))
else:
    dm = res[a.main][0]
    ok = dm.mean() > 0.0001 and (dm > 0).sum() >= 4
    L.append(f'G2 驗收（選定 β{a.main:+g}）：平均 {dm.mean():+.5f}（> +0.0001？）、正的 {int((dm > 0).sum())}／6（≥ 4？）→ {"驗收過" if ok else "驗收未過"}')
txt = '\n'.join(L)
print(txt)
open(a.out, 'w', encoding='utf-8').write(txt + '\n')
