"""把一批棋局轉成「依手數分段」的 v2 embedding 總和，存成 npz。之後在 CPU 上可以任意組合手數範圍，不必再用 GPU。
不給 split_json：快取裡的全部棋局（測試集用）。給 split_json：只取其中保留玩家（沒參與 v2 訓練）的合格棋局（模擬考用）。
用法: python -I src/embed_buckets.py <快取資料夾> <checkpoint> <輸出.npz> [split_json]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from cache import load_cache
from embed import EDGES, embed_games_buckets
from model_v2 import StyleNetV2


def main(cache_dir, ckpt, out, split_json=None):
    device = torch.device('cuda')
    idx, states, moves = load_cache(cache_dir)
    if split_json and split_json.endswith('.npy'):  # 直接指定要算的棋局列號
        rows = np.load(split_json)
    elif split_json:
        with open(split_json, encoding='utf-8') as f:
            held = json.load(f)['heldout_players']
        rows = np.flatnonzero(idx.player_id.isin(held).values & (idx.ok.values == 1) & (idx.n_moves.values >= 9))
    else:
        rows = np.arange(len(idx))
    with open(os.path.join(os.path.dirname(ckpt), 'args.json')) as f:
        a = json.load(f)
    model = StyleNetV2(a['channels'], a['blocks'])
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model = model.to(device)
    t0 = time.time()
    sums, counts = embed_games_buckets(model, states, idx, rows, device, moves)
    key = idx['key' if 'key' in idx else 'player_id'].to_numpy(dtype=str)[rows]
    np.savez(out, sums=sums.astype(np.float16), counts=counts.astype(np.int32), edges=EDGES, rows=rows, key=key, ckpt=ckpt)
    print(f'{len(rows):,} 盤、{int(counts.sum()):,} 個窗口，耗時 {(time.time() - t0) / 60:.1f} 分；'
          f'沒有任何窗口的盤數 {int((counts.sum(1) == 0).sum())}；已存到 {out}')


if __name__ == '__main__':
    main(*sys.argv[1:4], sys.argv[4] if len(sys.argv) > 4 else None)
