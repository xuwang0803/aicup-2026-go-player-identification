"""cline28（第六輪，11/21）：第二十八版 b（各半混合）的獨立核對與期望分數分析（E2 門檻）。不重用 build_mix.py／cline28_mix.py 的程式碼。
寫法沿用 experiments/round5/verify_mix.py（log 空間 logaddexp、lexsort 同分時題號小的在前），另加：
- 格式：1,601 行、全部 CRLF、表頭；列順序和基準提交檔、第二十六版 h 相同；舊題 800 列（混合版、基準、完整重排版）都和第二十六版 h 相同；
  新題每列 5 位候選不重複、都在本池；印 SHA-256。
- 輸入一致：基準與完整重排版的提交檔，要和各自 npz 的 P1 排序分數重新排出的前五名相同（npz 和 csv 是同一次執行的產物）。
- 參數敏感度：α 0.60／0.70／0.73／0.85／1.00 × w 0.4／0.5／0.6，第一名與前五名和選定版不同的題數（只記錄，不用來挑參數）。
  α 0.70 只用自我測驗校準（α·X 的 L 部分＝S／T_k），不靠 public 讀數；用來看 α 0.730 換掉以後檔案會不會變。
- 期望分數差（每池分開，800 題口徑＝Public／Private 的單位）：用基準、重排、各半三種機率，算完整重排版與混合版相對基準名單的期望分數差。
  混合版的兩平點 w*＝−E_基準／(E_重排 − E_基準)；後驗平均 w̄（runs/round5_1121/mix/belief_update_out.txt「全採信」：α 0.85／1.0／0.73／0.6
  是 0.353／0.394／0.417／0.453）下的期望＝w̄·E_重排＋(1−w̄)·E_基準。
- 事先登記的門檻（11/21 寫死）：E2＝private 的 w* ≤ 0.35（四個 α 的後驗平均下期望都不為負）；
  E3 合理範圍＝混合版第一名和基準不同的題數每池 ≤ 15（第二十七版 b 是 public 5、private 3）。
用第二十六版 h／第二十七版的輸入時，數字要和 runs/round5_1121/mix/verify_mix_out.txt、mixture_out.txt 相同（回歸核對）。只印統計量。
用法：python -I -X utf8 experiments/round6/cline28_verify.py --zero <zero.csv.npz> --rr <rr.csv.npz> --mix <混合版 csv> --base <第二十八版正式檔> --rrcsv <完整重排版 csv>
時間與記憶體（判斷）：30 秒以內、300 MB 以內。"""
import argparse
import hashlib
import math

import numpy as np
import pandas as pd

V26H = 'submissions/sub_1117_v26h.csv'
WBAR = [0.353, 0.394, 0.417, 0.453]
ap = argparse.ArgumentParser()
ap.add_argument('--zero', required=True)
ap.add_argument('--rr', required=True)
ap.add_argument('--mix', required=True)
ap.add_argument('--base', required=True)
ap.add_argument('--rrcsv', required=True)
ap.add_argument('--alpha', type=float, default=0.73)
ap.add_argument('--w', type=float, default=0.5)
ap.add_argument('--wstar_max', type=float, default=0.35)
ap.add_argument('--top1_max', type=int, default=15)
a = ap.parse_args()
T = [f'top_{t}' for t in range(1, 6)]
KS = [1, 2, 3, 5]
W5 = np.array([math.exp(-r) for r in range(5)])

raw = open(a.mix, 'rb').read()
n_lf, n_crlf = raw.count(b'\n'), raw.count(b'\r\n')
assert n_lf == 1601 and n_crlf == 1601, f'混合版要 1,601 行、全部 CRLF（LF {n_lf}、CRLF {n_crlf}）'
print(f'格式：{len(raw):,} 位元組、{n_lf:,} 行、CRLF {n_crlf:,} 個、單獨 LF {n_lf - n_crlf} 個；SHA-256 {hashlib.sha256(raw).hexdigest()}')
sub, base, rrs, h26 = (pd.read_csv(p) for p in (a.mix, a.base, a.rrcsv, V26H))
for nm, df in (('混合版', sub), ('基準', base), ('完整重排版', rrs)):
    assert list(df.columns) == ['question_id'] + T, f'{nm} 的表頭不對'
    assert list(df.question_id) == list(h26.question_id), f'{nm} 的列順序和第二十六版 h 不同'
sub, base, rrs, h26 = (df.set_index('question_id') for df in (sub, base, rrs, h26))
oldq = [x for x in h26.index if not x.startswith(('pub2_', 'priv2_'))]
assert len(oldq) == 800
for nm, df in (('混合版', sub), ('基準', base), ('完整重排版', rrs)):
    assert df.loc[oldq, T].equals(h26.loc[oldq, T]), f'{nm} 的舊題 800 列和第二十六版 h 不同'
print('舊題 800 列：混合版、基準、完整重排版都和第二十六版 h 相同；三份的表頭與列順序都和第二十六版 h 相同')
H, N = np.load(a.zero, allow_pickle=True), np.load(a.rr, allow_pickle=True)


def logp(X, al):
    Z = al * X
    return Z - np.logaddexp.reduce(Z, axis=1, keepdims=True)


def lists(Lm):
    """每列前五名：分數高的在前，同分時候選序號小的在前（和穩定排序相同）。"""
    out = np.empty((Lm.shape[0], 5), dtype=int)
    for i in range(Lm.shape[0]):
        out[i] = np.lexsort((np.arange(Lm.shape[1]), -Lm[i]))[:5]
    return out


def mixlog(pool, al, w):
    return np.logaddexp(np.log(w) + logp(N[f'{pool}_X'], al), np.log(1 - w) + logp(H[f'{pool}_X'], al))


E2 = {}
TOP1 = {}
for pool, pre in [('public', 'pub2'), ('private', 'priv2')]:
    q, c, k = H[f'{pool}_q'], H[f'{pool}_c'], np.asarray(H[f'{pool}_k'])
    assert np.array_equal(q, N[f'{pool}_q']) and np.array_equal(c, N[f'{pool}_c']) and np.array_equal(k, N[f'{pool}_k'])
    got, b5, r5 = (df.loc[list(q), T].to_numpy() for df in (sub, base, rrs))
    Lm = mixlog(pool, a.alpha, a.w)
    assert (c[lists(Lm)] == got).all(), f'{pool} 獨立重算的前五名和混合版提交檔不同'
    assert (c[lists(H[f'{pool}_X'])] == b5).all(), f'{pool} 基準提交檔和基準 npz 的排序不同（不是同一次執行的產物？）'
    assert (c[lists(N[f'{pool}_X'])] == r5).all(), f'{pool} 完整重排版提交檔和重排 npz 的排序不同'
    assert all(all(x.startswith(pre + '_p_') for x in r) and len(set(r)) == 5 for r in got), f'{pool} 有列的候選不在本池或重複'
    print(f'{pool}：獨立重算 400 題前五名和混合版提交檔完全相同；基準與完整重排版的提交檔和各自 npz 的排序相同')
    d1 = got[:, 0] != b5[:, 0]
    TOP1[pool] = int(d1.sum())
    print(f'{pool}：第一名和基準不同 {int(d1.sum())} 題（盤數 1／2／3／5：' + '／'.join(str(int((d1 & (k == kk)).sum())) for kk in KS)
          + f'）、和完整重排版不同 {int((got[:, 0] != r5[:, 0]).sum())} 題；前五名和基準不同 {int((got != b5).any(1).sum())} 題；'
          + f'完整重排版第一名和基準不同 {int((r5[:, 0] != b5[:, 0]).sum())} 題')
    sens = []
    for al in (0.6, 0.7, 0.73, 0.85, 1.0):
        for w in (0.4, 0.5, 0.6):
            t = c[lists(mixlog(pool, al, w))]
            sens.append(f'α{al}/w{w}:{int((t[:, 0] != got[:, 0]).sum())}/{int((t != got).any(1).sum())}')
    print(f'{pool}：參數敏感度（第一名／前五名和選定版不同的題數）' + ' '.join(sens))
    idx = {x: j for j, x in enumerate(c)}

    def score_mat(L):
        M = np.zeros((len(q), len(c)))
        for i, r in enumerate(L):
            for rk, x in enumerate(r):
                M[i, idx[x]] = W5[rk]
        return M
    S0, SR, SM = score_mat(b5), score_mat(r5), score_mat(got)
    E = {}
    for vn, P in (('基準', np.exp(logp(H[f'{pool}_X'], a.alpha))), ('重排', np.exp(logp(N[f'{pool}_X'], a.alpha))), ('各半', np.exp(Lm))):
        b = (P * S0).sum()
        E[vn] = (((P * SR).sum() - b) / 800, ((P * SM).sum() - b) / 800)
        print(f'{pool}｜用{vn}的機率：完整重排 {E[vn][0]:+.5f}，各半混合 {E[vn][1]:+.5f}')
    eh, er = E['基準'][1], E['重排'][1]
    if a.w == 0.5:
        assert abs(E['各半'][1] - (eh + er) / 2) < 1e-9, '各半機率下的期望應是兩種機率的平均'
    ws = -eh / (er - eh) if er > eh else float('inf')
    E2[pool] = (eh, er, ws)
    print(f'{pool}｜各半混合的兩平點 w* {ws:.3f}；後驗平均 w̄ ' + '／'.join(f'{x:.3f}' for x in WBAR) + ' 下的期望 '
          + '／'.join(f'{x * er + (1 - x) * eh:+.5f}' for x in WBAR) + '（800 題口徑）')
eh, er, ws = E2['private']
ok2 = ws <= a.wstar_max
print(f'E2（各半混合、private）：E_基準 {eh:+.5f}、E_重排 {er:+.5f}、兩平點 w* {ws:.3f}（門檻 ≤ {a.wstar_max}）→ {"過" if ok2 else "未過"}')
ok3 = max(TOP1.values()) <= a.top1_max
print(f'E3 合理範圍：混合版第一名和基準不同 public {TOP1["public"]}、private {TOP1["private"]} 題（上限 {a.top1_max}）→ {"過" if ok3 else "未過"}')
