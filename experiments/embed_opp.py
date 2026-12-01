"""算「對手」那一邊的 v2 分段向量：把快取的 color 欄黑白對調，其餘照 src/embed_buckets.py（輸出格式相同，多一個 opp=True）。
用途：看對手的棋風（伺服器依段位配對、常下的固定對手）能不能幫忙認出題目的玩家。
用法: python -I experiments/embed_opp.py <快取資料夾> <checkpoint> <輸出.npz>
"""
import json
import os
import sys
import time

sys.path.insert(0, 'src')
import numpy as np
import torch

from cache import load_cache
from embed import EDGES, embed_games_buckets
from model_v2 import StyleNetV2


def main(cache_dir, ckpt, out):
    idx, states, moves = load_cache(cache_dir)
    idx = idx.copy()
    idx['color'] = np.where(idx.color.values == 'B', 'W', 'B')
    rows = np.arange(len(idx))
    with open(os.path.join(os.path.dirname(ckpt), 'args.json')) as f:
        a = json.load(f)
    model = StyleNetV2(a['channels'], a['blocks'])
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model = model.to('cuda')
    t0 = time.time()
    sums, counts = embed_games_buckets(model, states, idx, rows, torch.device('cuda'), moves)
    np.savez(out, sums=sums.astype(np.float16), counts=counts.astype(np.int32), edges=EDGES, rows=rows,
             key=idx.key.to_numpy(dtype=str), ckpt=ckpt, opp=True)
    print(f'對手那一邊：{len(rows):,} 盤、{int(counts.sum()):,} 個窗口，耗時 {(time.time() - t0) / 60:.1f} 分；'
          f'沒有任何窗口的盤數 {int((counts.sum(1) == 0).sum())}；已存到 {out}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
