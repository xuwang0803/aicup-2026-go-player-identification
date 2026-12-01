"""cline28（第六輪，11/21）：experiments/round5/build_mix.py 的參數化複本（原檔不動）。混合與排序的計算逐行照抄 build_mix.py，
只把寫死的參考檔改成 --ref，另加核對（不改寫出的內容）。
- 輸入：兩版的 P1 排序分數（experiments/round5/ltr_real_dump.py 存的 <out>.npz）：--zero＝基準（第二十八版，--zero 1 寫出的那份）、
  --rr＝基準加每池自學重排（完整重排版）。
- 機率 softmax(α·X)；P＝w·P_重排＋(1−w)·P_基準。α 0.730、w 0.5 是預設，和第二十七版 b 相同，事先登記、不重調。
- 每池分開算；舊題 800 列照抄 --ref；列的順序和 --ref 相同。
- 另加的核對：兩份 npz 的題號、候選、盤數相同；舊題 800 列和 submissions/sub_1117_v26h.csv 相同；寫出後 1,601 行、全部 CRLF。
用 submissions/sub_1117_v26h.csv 當 --ref、兩份 npz 是第二十六版 h 與第二十七版時，寫出的檔要和
runs/round5_1121/mix/sub_v27b_mix.csv 逐位元相同（SHA-256 c639cd4b…0e42）。只印統計量。
用法：python -I -X utf8 experiments/round6/cline28_mix.py --zero <zero.csv.npz> --rr <rr.csv.npz> --ref <第二十八版正式檔> --out <輸出 csv>
時間與記憶體（判斷）：幾秒、200 MB 以內。"""
import argparse

import numpy as np
import pandas as pd

V26H = 'submissions/sub_1117_v26h.csv'
ap = argparse.ArgumentParser()
ap.add_argument('--zero', required=True)
ap.add_argument('--rr', required=True)
ap.add_argument('--ref', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--alpha', type=float, default=0.730)
ap.add_argument('--w', type=float, default=0.5)
a = ap.parse_args()
A, WN = a.alpha, a.w
H, N = np.load(a.zero, allow_pickle=True), np.load(a.rr, allow_pickle=True)


def sm(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


rows = []
for pool, pre in [('public', 'pub2'), ('private', 'priv2')]:
    q, c = H[f'{pool}_q'], H[f'{pool}_c']
    assert np.array_equal(q, N[f'{pool}_q']) and np.array_equal(c, N[f'{pool}_c'])
    assert np.array_equal(H[f'{pool}_k'], N[f'{pool}_k']), f'{pool} 兩份 npz 的盤數不同'  # cline28 加
    P = WN * sm(A * N[f'{pool}_X']) + (1 - WN) * sm(A * H[f'{pool}_X'])
    t5 = np.argsort(-P, axis=1, kind='stable')[:, :5]
    rows += [[q[i]] + [c[j] for j in t5[i]] for i in range(len(q))]
new = pd.DataFrame(rows, columns=['question_id'] + [f'top_{t}' for t in range(1, 6)])
ref = pd.read_csv(a.ref)
old = ref[~ref.question_id.isin(new.question_id)]
assert len(old) == 800
sub = pd.concat([old, new], ignore_index=True)
assert len(sub) == 1600 and sub.question_id.is_unique
assert list(sub.question_id) == list(ref.question_id), '列的順序要和 --ref 相同'
for pre in ['pub2', 'priv2']:
    part = sub[sub.question_id.str.startswith(pre + '_q_')]
    assert len(part) == 400 and part[[f'top_{t}' for t in range(1, 6)]].apply(lambda r: r.str.startswith(pre + '_p_').all() and r.is_unique, axis=1).all()
T5 = [f'top_{t}' for t in range(1, 6)]  # cline28 加：舊題 800 列和第二十六版 h 相同
h26 = pd.read_csv(V26H).set_index('question_id')
oldq = [x for x in h26.index if not x.startswith(('pub2_', 'priv2_'))]
assert len(oldq) == 800 and sub.set_index('question_id').loc[oldq, T5].equals(h26.loc[oldq, T5]), '舊題 800 列要和第二十六版 h 相同'
sub.to_csv(a.out, index=False)
raw = open(a.out, 'rb').read()  # cline28 加：1,601 行、全部 CRLF
n_lf, n_crlf = raw.count(b'\n'), raw.count(b'\r\n')
assert n_lf == 1601 and n_crlf == 1601, f'行數或換行不對：LF {n_lf}、CRLF {n_crlf}'
print(f'已寫出 {a.out}（α {A}、重排版權重 {WN}）；{len(raw):,} 位元組、1,601 行、全部 CRLF；舊題 800 列和第二十六版 h 相同')
