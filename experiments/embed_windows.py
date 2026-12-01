"""新題測試集每個窗口（目標玩家的每一手，從第 7 手起）的 v2 向量，存成 npz：emb（窗口數 × 256，float16）、row（棋局列號）、k（手數）。
算法和 src/embed.py 的 embed_games_buckets 相同（只是不分段加總），給 experiments/selftest_head.py 在固定向量上訓練候選分類頭。
用法: python -I experiments/embed_windows.py <runs 底下的模型資料夾> <輸出.npz>
"""
import json
import os
import sys
import time

sys.path.insert(0, 'src')
import numpy as np
import torch

from cache import load_cache, positions_by_color
from model_v2 import StyleNetV2, v2_windows


@torch.no_grad()
def main(folder, out, cache='data/cache/tests_1111', batch=4096):
    device = torch.device('cuda')
    idx, states, moves = load_cache(cache)
    off, nm, isb = idx.offset.values.astype(np.int64), idx.n_moves.values, (idx.color == 'B').values
    pos = [positions_by_color(moves, int(off[r]), int(nm[r]), bool(isb[r]), min_k=7) for r in range(len(idx))]
    row = np.concatenate([np.full(len(p), r, np.int32) for r, p in enumerate(pos)])
    pos = np.concatenate(pos)
    kk = pos - off[row]
    ck = f'runs/{folder}/final.pth'
    with open(f'runs/{folder}/args.json') as f:
        a = json.load(f)
    model = StyleNetV2(a['channels'], a['blocks'])
    model.load_state_dict(torch.load(ck, map_location='cpu'))
    model = model.to(device).eval()
    emb = np.empty((len(pos), 256), np.float16)
    t0 = time.time()
    for s in range(0, len(pos), batch):
        sl = slice(s, s + batch)
        x, pt = v2_windows(states, moves, pos[sl], isb[row[sl]])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = model(torch.from_numpy(x).to(device).float(), torch.from_numpy(pt).to(device), torch.from_numpy(kk[sl]).to(device)).float()
        emb[sl] = e.cpu().numpy().astype(np.float16)
    np.savez(out, emb=emb, row=row, k=kk.astype(np.int16), key=idx.key.to_numpy(dtype=str), ckpt=ck)
    print(f'{folder}：{len(idx):,} 盤、{len(pos):,} 個窗口，耗時 {(time.time() - t0) / 60:.1f} 分；已存到 {out}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
