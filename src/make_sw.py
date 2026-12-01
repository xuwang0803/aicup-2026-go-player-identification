"""從 val_v1 保留玩家（沒參與 v2 訓練）的每盤 v2 向量估計白化用的 Sw，給 predict.py --sw_ref 使用。
Sw：兩種顏色的棋局合併（HD≤1、有窗口），每盤減去該玩家所有棋局的平均。
跨色題（候選執黑、題目執白）時，用候選池估計的 Sw 會讓 v2 接近亂猜；這種 Sw 把同一人跨顏色的差異也算進去，
同色題的分數則和候選池 Sw 相同（實驗紀錄「白化的 Sw 從哪裡估計」）。
用法: python -I src/make_sw.py <embed_buckets.py 產生的保留玩家 npz> <輸出 npz>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from cache import load_cache
from embed import range_means


def main(src, out):
    idx, _, _ = load_cache('data/cache/train')
    d = np.load(src)
    m, ok = range_means(d['sums'], d['counts'], d['edges'], 7)
    info = idx.iloc[d['rows']][['player_id', 'hd']].reset_index(drop=True)
    keep = np.flatnonzero(((info.hd <= 1).to_numpy()) & ok)
    pid = info.player_id.to_numpy()[keep]
    codes, uniq = np.unique(pid, return_inverse=True)
    sums = np.zeros((len(codes), m.shape[1]))
    np.add.at(sums, uniq, m[keep])
    R = m[keep] - (sums / np.bincount(uniq)[:, None])[uniq]
    Sw = R.T @ R / len(R)
    np.savez(out, Sw=Sw, ckpt=d['ckpt'], n_games=len(keep), n_players=len(codes))
    print(f'Sw 由 {len(codes)} 位保留玩家、{len(keep):,} 盤估計（模型 {d["ckpt"]}），已存到 {out}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
