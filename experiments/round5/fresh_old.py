"""fresh：舊題（pub_／priv_，每題 5～20 盤、候選 100 盤、一題對一人）的把握程度（只印統計量）。
完全照 runs/reg_final5.csv 的做法重算分數：開局習慣（habits2 權重）＋ 0.5 × v2 五個模型（L、P、sg、sg12、sg11，保留玩家 Sw 白化 α 0.001），
校正 balanced（題數＝候選數）tau 0.1；核對第一名和 reg_final5.csv 相同，再印邊際分布、不確定的題數，存分數矩陣供之後獨立核對用。
輸出 runs/round5_1121/fresh/old.txt、old_scores.npz（只有分數，沒有棋譜）。"""
import json
import sys

sys.path.insert(0, 'src')
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from cache import load_cache
from embed import range_means
from predict import POOLS, calibrate, habit_scores, load_tests, v2_scores, zs

OUT = 'runs/round5_1121/fresh/'
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


games, questions, cands = load_tests('data/tests_1030/tests')
idx, _, moves = load_cache('data/cache/tests_1030')
assert len(idx) == len(games) and (idx.key.values == games.key.values).all()
w = json.load(open('data/split/habits2_weights.json'))
names = ['v2_long', 'v2_pc36k', 'v2_sg36k', 'v2_sg_s12', 'v2_sg_s11']
models, sws = [], []
for n in names:
    d = np.load(f'runs/{n}/final_b_tests1030.npz', allow_pickle=True)
    assert (d['key'].astype(str) == idx.key.to_numpy(dtype=str)).all()
    models.append(range_means(d['sums'], d['counts'], d['edges'], 7) + range_means(d['sums'], d['counts'], d['edges'], 7))
    sws.append(np.load(f'runs/{n}/sw_heldout.npz')['Sw'])
ref = pd.read_csv('runs/reg_final5.csv')
ref1 = dict(zip(ref.question_id, ref.top_1))
save = {}
okv = idx.ok.to_numpy()
for pool, _ in POOLS:
    sub = idx[idx.pool == pool]
    cg = [sub.index[(sub.kind == 'cand') & (sub.key == p)].tolist() for p in cands[pool]]
    qg = [sub.index[(sub.kind == 'query') & (sub.key == q)].tolist() for q in questions[pool]]
    cg = [[r for r in g if okv[r]] or g for g in cg]
    qg = [[r for r in g if okv[r]] or g for g in qg]
    S_h = habit_scores(idx, moves, cg, qg, w)
    S_v = v2_scores(models, cg, qg, 0.001, sws)
    S = zs(S_h) + 0.5 * zs(S_v)
    R, pmax = calibrate(S, 'cap', 0.1, 0.8)
    top = R.argmax(1)
    same = sum(ref1[q] == cands[pool][t] for q, t in zip(questions[pool], top))
    log(f'== {pool}：重算第一名和 reg_final5.csv 相同 {same}／{len(top)}')
    raw = S.argmax(1)
    log(f'  不校正第一名涵蓋 {len(set(raw))} 位；校正後改變 {int((raw != top).sum())} 題')
    # 匈牙利一對一（最大化 S 總和）和校正結果是否一致
    r_, c_ = linear_sum_assignment(-S)
    hung = np.empty(len(S), int)
    hung[r_] = c_
    log(f'  匈牙利（S 總和最大）和校正第一名相同 {(hung == top).sum()}／{len(top)}')
    # 校正後每題分配的機率（tau 0.1 的 Sinkhorn 列正規化）
    L = R - R.max(1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(1, keepdims=True)
    s = np.sort(P, 1)[:, ::-1]
    log('  校正後第一名機率分位（0／1／2／5／10%）：' + '／'.join(f'{x:.3f}' for x in np.quantile(s[:, 0], [0, .01, .02, .05, .1])))
    log(f'  第一名機率 < 0.5／0.9／0.99 的題數：{int((s[:, 0] < .5).sum())}／{int((s[:, 0] < .9).sum())}／{int((s[:, 0] < .99).sum())}')
    # 不校正的 S 列內第一、二名差（標準化單位）
    s2 = np.sort(S, 1)[:, ::-1]
    gap = s2[:, 0] - s2[:, 1]
    log('  不校正 S 第一減第二名差分位（0／1／5／10／50%）：' + '／'.join(f'{x:.3f}' for x in np.quantile(gap, [0, .01, .05, .1, .5])))
    # 交換一對的代價：對每題 i，把答案改成次佳可行的一對交換（i→top[j]、j→top[i]）時 S 總和的最小損失
    swap_cost = np.full(len(S), np.inf)
    for i in range(len(S)):
        j_all = np.arange(len(S))
        cost = (S[i, top[i]] + S[j_all, top[j_all]]) - (S[i, top[j_all]] + S[j_all, top[i]])
        cost[i] = np.inf
        swap_cost[i] = cost.min()
    log('  最便宜的一對交換在 S 總和的損失分位（0／1／2／5／10%）：' + '／'.join(f'{x:.3f}' for x in np.quantile(swap_cost, [0, .01, .02, .05, .1])))
    nq = [len(g) for g in qg]
    unc = np.argsort(swap_cost)[:20]
    log('  最不確定的 20 題（依交換損失）：題目盤數 ' + ' '.join(str(nq[i]) for i in unc) + '；第一名機率 ' + ' '.join(f'{s[i, 0]:.2f}' for i in unc))
    save[f'S|{pool}'] = S
    save[f'R|{pool}'] = R
    save[f'swap|{pool}'] = swap_cost
    save[f'q|{pool}'] = np.array(questions[pool])
    save[f'c|{pool}'] = np.array(cands[pool])
np.savez(OUT + 'old_scores.npz', **save)
with open(OUT + 'old.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
