"""候選分類頭（正式提交用）的「扣共同成分 MLP」版，給 KataGo 主幹特徵（runs/win/kg_r1d_z.npz）用。
訓練函式直接用 experiments/kgx_A_heads.py 的 train_head（11/13 多代理流程軌道 A 驗證過：hid 512、扣共同成分、每段 256 個窗口；
每步 64 位候選、s=30、m=0.2、lr 3e-3、3000 步），和自我測驗版逐步相同。差別只在資料盤：自我測驗是 10−k 盤，這裡是每位候選全部 10 盤，
題目是本池的新題。兩池完全分開（官方 Q10）：一次只把一池的窗口放上顯示卡，共同成分的平均只用本池候選盤，題目盤不參與訓練。
輸出格式同 src/head.py（S_池、q_池、c_池），給 src/predict2.py --head_groups。
用法: python -I -X utf8 src/head_mlpc.py --win runs/win/kg_r1d_z.npz --out runs/head/kgZ_mlpc256.npz [--seed 0]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'experiments')
import numpy as np
import torch

from cache import load_cache
from kgx_A_heads import load_emb, train_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default='data/cache/tests_1111')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--hid', type=int, default=512)
    ap.add_argument('--M', type=int, default=256)
    ap.add_argument('--k_from', type=int, default=7)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.12)  # 顯示卡同時在訓練別的模型
    dev = torch.device('cuda')
    idx = load_cache(args.cache)[0]
    with np.load(args.win, allow_pickle=True) as w:
        assert (w['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), '窗口向量和快取的棋局順序對不上'
        row, kk = w['row'], w['k'].astype(np.int64)
    assert (np.diff(row) >= 0).all()
    mm = load_emb(args.win)
    pool_of = idx.pool.values
    r_all = np.arange(len(idx))
    out = {'win': args.win, 'cfg': json.dumps(vars(args))}
    for pool in ['public', 'private']:  # 候選與題目的順序和 src/head.py 相同，predict2.py 會核對
        sub = idx[idx.pool == pool]
        cand = sub[sub.kind == 'cand']
        ckeys = list(dict.fromkeys(cand.key))
        cg = [cand.index[cand.key == c].to_numpy() for c in ckeys]
        qry = sub[sub.kind == 'query']
        qkeys = list(dict.fromkeys(qry.key))
        qg = [qry.index[qry.key == q].to_numpy() for q in qkeys]
        assert not set(np.concatenate(cg).tolist()) & set(np.concatenate(qg).tolist())
        keep = np.flatnonzero((pool_of[row] == pool) & (kk >= args.k_from))  # 只有本池（候選＋題目）的窗口
        emb = torch.from_numpy(np.asarray(mm[keep])).to(dev)
        rowp = row[keep]
        start, end = np.searchsorted(rowp, r_all), np.searchsorted(rowp, r_all, side='right')
        S = train_head(emb, start, end, cg, qg, steps=args.steps, seed=args.seed, hid=args.hid, M=args.M, center=True)
        assert S.shape == (len(qg), len(cg)) and np.isfinite(S).all()
        out[f'S_{pool}'] = S.astype(np.float32)
        out[f'q_{pool}'] = np.array(qkeys)
        out[f'c_{pool}'] = np.array(ckeys)
        print(f'{pool}：候選 {len(cg)} 位、題目 {len(qg)} 題、窗口 {len(keep):,} 個完成', flush=True)
        del emb
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)
    print('已存到', args.out)


if __name__ == '__main__':
    main()
