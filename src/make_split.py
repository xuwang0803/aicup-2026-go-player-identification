"""建立本機模擬考：從訓練集抽出 400 位玩家（每個等級 40 位），模仿正式測試的結構。
每位玩家：100 盤當候選庫、另外 5～20 盤當題目（一人一題）。這 400 人的所有棋譜都不能拿來訓練驗證用模型。
用法: python -I src/make_split.py <cache_dir> <out_json> [seed]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from cache import RANKS


def main(cache_dir, out_json, seed):
    idx = pd.read_csv(os.path.join(cache_dir, 'index.csv'))
    idx['row'] = np.arange(len(idx))
    good = idx[(idx.ok == 1) & (idx.n_moves >= 9)]
    cnt = good.player_id.value_counts()
    eligible = set(cnt[cnt >= 120].index)
    rng = np.random.default_rng(seed)

    heldout, candidates, queries = [], {}, []
    for r in RANKS:
        pool = sorted(p for p in good[good['rank'] == r].player_id.unique() if p in eligible)
        chosen = rng.choice(pool, 40, replace=False)
        heldout.extend(chosen.tolist())
        print(f'{r:>3}: 合格玩家 {len(pool)} 位，抽 40 位')
    for p in heldout:
        rows = good[good.player_id == p].row.values.copy()
        rng.shuffle(rows)
        q = int(rng.integers(5, 21))
        candidates[p] = rows[:100].tolist()
        queries.append({'qid': f'val_q_{len(queries):04d}', 'player_id': p, 'rows': rows[100:100 + q].tolist()})

    order = rng.permutation(len(queries))
    queries = [queries[i] for i in order]
    for i, q in enumerate(queries):
        q['qid'] = f'val_q_{i:04d}'
    out = {'seed': seed, 'heldout_players': heldout, 'candidates': candidates, 'queries': queries}
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    excluded = int(idx.player_id.isin(heldout).sum())
    sizes = [len(q['rows']) for q in queries]
    print(f'模擬考: {len(heldout)} 位候選玩家 × 100 盤, {len(queries)} 題（每題 {min(sizes)}～{max(sizes)} 盤，平均 {np.mean(sizes):.1f}）')
    print(f'訓練時需排除這些玩家的全部 {excluded:,} 盤（佔訓練集 {excluded / len(idx):.1%}）')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2026)
