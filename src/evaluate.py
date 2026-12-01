"""在本機模擬考上評分。
用法: python -I src/evaluate.py <cache_dir> <split_json> <checkpoint> [max_windows|all] [out_npz]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from cache import load_cache
from embed import embed_games, pool_mean, rank_candidates, score
from network import GoPlayerResNet


def evaluate(model, idx, states, split, device, max_windows=None, kind='baseline', moves=None, min_k=7):
    cand_players = list(split['candidates'].keys())
    cand_rows = [split['candidates'][p] for p in cand_players]
    q_rows = [q['rows'] for q in split['queries']]
    all_rows = [r for g in cand_rows for r in g] + [r for g in q_rows for r in g]
    sums, counts = embed_games(model, states, idx, all_rows, device, max_windows=max_windows,
                               kind=kind, moves=moves, min_k=min_k)
    groups, k = [], 0
    for g in cand_rows + q_rows:
        groups.append(list(range(k, k + len(g))))
        k += len(g)
    means = pool_mean(sums, counts, groups)
    c, q = means[:len(cand_rows)], means[len(cand_rows):]
    pos = {p: i for i, p in enumerate(cand_players)}
    truth = np.array([pos[x['player_id']] for x in split['queries']])
    res = {}
    for m in ['l2', 'cos', 'center_cos']:
        res[m] = score(rank_candidates(q, c, m), truth)
    return res, (c, q, truth, sums, counts)


def main(cache_dir, split_json, ckpt, max_windows, out_npz):
    device = torch.device('cuda')
    idx, states, _ = load_cache(cache_dir)
    with open(split_json, encoding='utf-8') as f:
        split = json.load(f)
    model = GoPlayerResNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    t0 = time.time()
    res, (c, q, truth, sums, counts) = evaluate(model, idx, states, split, device, max_windows)
    for m, (s, t1, t5) in res.items():
        print(f'{m:>10}: 分數 {s:.4f} | top-1 {t1:.3f} | top-5 {t5:.3f}')
    print(f'耗時 {(time.time() - t0) / 60:.1f} 分')
    if out_npz:
        np.savez(out_npz, c=c, q=q, truth=truth, sums=sums, counts=counts)


if __name__ == '__main__':
    mw = sys.argv[4] if len(sys.argv) > 4 else 'all'
    main(sys.argv[1], sys.argv[2], sys.argv[3], None if mw == 'all' else int(mw),
         sys.argv[5] if len(sys.argv) > 5 else None)
