"""第十一輪（主對話）b05＋HYB 正式檔（不寫 submissions/，不上傳）。
讀 b05 兩路 dump 的 X（runs/round11_1124/hd/real/b05/zero_b05.csv.npz、rr_b05.csv.npz，P1 之後），照 experiments/round6/cline28_mix.py
各半混合機率（α 0.73、重排版權重 0.5），取 log 加 w·C_HYB（runs/round11_1124/K/real/C_HYB.npz，K 照 Codex 寫法重算的真實題成分），
穩定排序取前五名。舊題 800 列與列順序照 --ref（b05 提交檔）。w＝0 時走同一條 log 路徑，輸出應和 --ref 逐位元相同。只印統計量。
用法：python -I -X utf8 experiments/round11/hyb_real.py --w 0.12 --out runs/round11_1124/hyb/real/sub_hyb012.csv"""
import argparse
import hashlib

import numpy as np
import pandas as pd

B05 = 'runs/round11_1124/hd/real/b05/'
ap = argparse.ArgumentParser()
ap.add_argument('--w', type=float, required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--ref', default=B05 + 'sub_b05_mix.csv')
a = ap.parse_args()
A, WN = 0.730, 0.5
H, N = np.load(B05 + 'zero_b05.csv.npz', allow_pickle=True), np.load(B05 + 'rr_b05.csv.npz', allow_pickle=True)
C = np.load('runs/round11_1124/K/real/C_HYB.npz', allow_pickle=True)


def sm(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


rows, info = [], []
for pool, pre in [('public', 'pub2'), ('private', 'priv2')]:
    q, c, k = H[f'{pool}_q'], H[f'{pool}_c'], H[f'{pool}_k']
    assert np.array_equal(q, N[f'{pool}_q']) and np.array_equal(c, N[f'{pool}_c']) and np.array_equal(k, N[f'{pool}_k'])
    assert np.array_equal(q, C[f'{pool}_q']) and np.array_equal(c, C[f'{pool}_c']) and np.array_equal(k, C[f'{pool}_k']), f'{pool} C_HYB 的題目、候選或盤數順序和 b05 不同'
    Cm = C[f'{pool}_C'].astype(np.float64)
    assert Cm.shape == (400, 600) and np.isfinite(Cm).all()
    P = WN * sm(A * N[f'{pool}_X']) + (1 - WN) * sm(A * H[f'{pool}_X'])
    with np.errstate(divide='ignore'):
        S = np.log(P) + a.w * Cm
    t5 = np.argsort(-S, axis=1, kind='stable')[:, :5]
    p5 = np.argsort(-P, axis=1, kind='stable')[:, :5]
    info.append(f'{pool}：C_HYB 列平均絕對值最大 {np.abs(Cm.mean(1)).max():.1e}、列標準差平均 {Cm.std(1).mean():.4f}；'
                f'加 w·C 後第一名改變 {int((t5[:, 0] != p5[:, 0]).sum())} 題、前五名任一改變 {int((t5 != p5).any(1).sum())} 題（相對 b05 的機率排序）')
    rows += [[q[i]] + [c[j] for j in t5[i]] for i in range(len(q))]
new = pd.DataFrame(rows, columns=['question_id'] + [f'top_{t}' for t in range(1, 6)])
ref = pd.read_csv(a.ref)
old = ref[~ref.question_id.isin(new.question_id)]
assert len(old) == 800
sub = pd.concat([old, new], ignore_index=True)
order = {x: i for i, x in enumerate(ref.question_id)}
sub = sub.sort_values('question_id', key=lambda s: s.map(order)).reset_index(drop=True)
assert list(sub.question_id) == list(ref.question_id) and sub.question_id.is_unique and len(sub) == 1600
for pre in ['pub2', 'priv2']:
    part = sub[sub.question_id.str.startswith(pre + '_q_')]
    assert len(part) == 400 and part[[f'top_{t}' for t in range(1, 6)]].apply(lambda r: r.str.startswith(pre + '_p_').all() and r.is_unique, axis=1).all()
sub.to_csv(a.out, index=False)
raw = open(a.out, 'rb').read()
assert raw.count(b'\n') == 1601 and raw.count(b'\r\n') == 1601, '行數或換行不對'
T5 = [f'top_{t}' for t in range(1, 6)]
for pre in ['pub2', 'priv2']:
    m = sub.question_id.str.startswith(pre + '_q_')
    info.append(f'{pre}：和 b05 比，第一名不同 {int((sub[m].top_1.values != ref[m].top_1.values).sum())} 題、前五名任一不同 {int((sub[m][T5].values != ref[m][T5].values).any(1).sum())} 題')
m = ~sub.question_id.str.startswith(('pub2_q_', 'priv2_q_'))
info.append(f'舊題 {int(m.sum())} 列和 b05 相同：{sub[m].equals(ref[m])}')
info.append(f'已寫出 {a.out}（w {a.w:g}）；{len(raw):,} 位元組、1,601 行、全部 CRLF；SHA-256 {hashlib.sha256(raw).hexdigest()}')
info.append(f'b05 參考檔 SHA-256 {hashlib.sha256(open(a.ref, "rb").read()).hexdigest()}；和參考檔逐位元相同：{raw == open(a.ref, "rb").read()}')
print('\n'.join(info))
