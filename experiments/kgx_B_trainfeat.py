"""訓練集玩家的「每盤平均選擇殘差」，給 kgx_B_plda_tr.py 當 PLDA 共變異數的外部資料。
來源是 experiments/kg_trunk_train.py --resid 抽好的資料夾（emb.npy：手數 × 384×層數，層名在 meta.npz 的 layers；
目標玩家第 7 手以後、每隔一手取一次）。每盤把該盤的手加總、除以手數，各層分開存。玩家與執色從訓練快取（data/cache/train）的 row 查，
不讀 meta.npz 裡用 pickle 存的 player 欄。
輸出：mean（盤數 × 層數 × 384，float32）、cnt、row、player、color、src（第幾個資料夾）、layers。
用法: python -I -X utf8 experiments/kgx_B_trainfeat.py runs/kgx_B_trainfeat_r1d_res.npz runs/kgtrain_p3000g8s2_res runs/kgtrain_p4000g8s2_res
"""
import os
import sys
import time

sys.path.insert(0, 'src')
import numpy as np

from cache import load_cache

CHUNK = 65536


def game_means(d):
    with np.load(os.path.join(d, 'meta.npz'), allow_pickle=False) as m:
        row, k, n, layers = m['row'], m['k'], int(m['n']), m['layers'].astype(str)
        assert bool(m['resid']), f'{d} 不是選擇殘差'
    assert len(row) == n and (np.diff(row) >= 0).all() and k.min() >= 7
    emb = np.load(os.path.join(d, 'emb.npy'), mmap_mode='r')
    assert emb.shape[1] == 384 * len(layers) and emb.dtype == np.float16
    g = np.cumsum(np.r_[True, row[1:] != row[:-1]]) - 1  # 每手屬於第幾盤（同一盤的手連在一起）
    G = int(g[-1]) + 1
    sums = np.zeros((G, emb.shape[1]))
    for s in range(0, n, CHUNK):
        x = np.asarray(emb[s:min(s + CHUNK, n)], dtype=np.float32)
        assert np.isfinite(x).all()
        gg = g[s:s + len(x)]
        cut = np.flatnonzero(np.r_[True, gg[1:] != gg[:-1]])
        sums[gg[cut]] += np.add.reduceat(x, cut, axis=0)
    cnt = np.bincount(g, minlength=G)
    return sums / cnt[:, None], cnt, row[np.r_[True, row[1:] != row[:-1]]], list(layers)


def main(out, *dirs):
    t0 = time.time()
    idx = load_cache('data/cache/train')[0]
    parts = [game_means(d) for d in dirs]
    assert all(p[3] == parts[0][3] for p in parts)
    mean = np.concatenate([p[0] for p in parts]).reshape(-1, len(parts[0][3]), 384).astype(np.float32)
    cnt = np.concatenate([p[1] for p in parts])
    row = np.concatenate([p[2] for p in parts])
    src = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
    assert len(np.unique(row)) == len(row), '兩個資料夾有重複的盤'
    player = idx.player_id.to_numpy(dtype=str)[row]
    color = idx.color.to_numpy(dtype=str)[row]
    assert set(np.unique(color)) == {'B', 'W'}
    np.savez(out, mean=mean, cnt=cnt, row=row, player=player, color=color, src=src, layers=np.array(parts[0][3]))
    _, pc = np.unique(player, return_counts=True)
    print(f'{len(row):,} 盤、{len(pc):,} 位玩家（每人 {pc.min()}～{pc.max()} 盤）、每盤 {cnt.min()}～{cnt.max()} 手（中位數 {int(np.median(cnt))}）、'
          f'執黑 {int((color == "B").sum()):,} 盤；耗時 {time.time() - t0:.0f} 秒；已存到 {out}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
