"""第九輪快測：對局情境指紋。KataGo humanv0 可設定時間規則、年代、平台、是否計分、段位。
同一盤棋在不同設定下的平均 log 機率差，可能反映這盤是快棋還是慢棋、偏哪個年代的下法。
若同一位玩家的 10 盤在這些差值上很一致，就是現有管線沒用過的資訊（現有特徵只換段位）。

這支只抽一部分 public 候選、存每盤每設定的 log 機率總和，分析在 meta_fp_analyze.py。只用候選盤，不碰題目。
用法: python -I -X utf8 experiments/round9/meta_fp_probe.py [--n_players 150 --n_pos 40]
"""
import argparse
import datetime
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_torch import INV_RANK, Board, SGFMetadata  # noqa: E402
from kg_trunk import _init, _work, load_cache, load_model  # noqa: E402

S = SGFMetadata
D22 = datetime.date(2022, 6, 1)
BYO = dict(tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200.0, periodTimeSeconds=30.0, byoYomiPeriods=5)


def meta(source=S.SOURCE_FOX, date=D22, rank='1d', tc=None, **extra):
    r = INV_RANK[rank]
    kw = dict(inverseBRank=r, inverseWRank=r, bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True, gameDate=date, source=source)
    kw.update(BYO if tc is None else tc)
    kw.update(extra)
    return S(**kw).get_metadata_row(nextPlayer=Board.BLACK, boardArea=361)


def byo(main, period, n):
    return dict(tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=float(main), periodTimeSeconds=float(period), byoYomiPeriods=n)


# 第一個是參考設定（11/15 kg_profile_probe 量到最貼近比賽資料的野狐 2022 讀秒）
SETTINGS = [
    ('ref_fox22_1d', 'ref', meta()),
    ('tc_byo0_10x3', 'tc', meta(tc=byo(0, 10, 3))),
    ('tc_60_10x3', 'tc', meta(tc=byo(60, 10, 3))),
    ('tc_3600_60x5', 'tc', meta(tc=byo(3600, 60, 5))),
    ('tc_abs600', 'tc', meta(tc=dict(tcIsUnknown=False, tcIsAbsolute=True, mainTimeSeconds=600.0))),
    ('tc_unknown', 'tc', meta(tc=dict(tcIsUnknown=True))),
    ('rated_no', 'tc', meta(gameRatednessIsUnknown=False, gameIsUnrated=True)),
    ('date_2016', 'era', meta(date=datetime.date(2016, 9, 1))),
    ('date_2019', 'era', meta(date=datetime.date(2019, 6, 1))),
    ('src_kgs', 'src', meta(source=S.SOURCE_KGS)),
    ('src_tygem', 'src', meta(source=S.SOURCE_TYGEM)),
    ('src_ogs', 'src', meta(source=S.SOURCE_OGS)),
    ('rank_5k', 'rank', meta(rank='5k')),
    ('rank_5d', 'rank', meta(rank='5d')),
    ('rank_9d', 'rank', meta(rank='9d')),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_players', type=int, default=150)
    ap.add_argument('--n_pos', type=int, default=40)
    ap.add_argument('--pool', default='public')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--out', default='runs/round9_1122/meta_fp/probe.npz')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.5)
    model, cfg, _ = load_model(dev, swa=False)
    idx = load_cache('data/cache/tests_1111')[0]
    cand = idx[(idx.kind == 'cand') & (idx.pool == args.pool)]
    keys = np.sort(np.random.default_rng(20261122).choice(cand.key.unique(), args.n_players, replace=False))
    rows = np.sort(cand.index[cand.key.isin(keys)].values)
    B, G, A, T, GID = [], [], [], [], []
    with Pool(args.workers, initializer=_init, initargs=(cfg, 'self')) as pool:
        for r, bins, globs, acts, turns in pool.imap(_work, rows, chunksize=4):
            if bins is None:
                continue
            keep = np.where(turns >= 7)[0]
            if len(keep) > args.n_pos:
                keep = keep[np.round(np.linspace(0, len(keep) - 1, args.n_pos)).astype(int)]
            B.append(bins[keep])
            G.append(globs[keep])
            A.append(acts[keep])
            T.append(turns[keep])
            GID.append(np.full(len(keep), r))
    B, G = np.concatenate(B), np.concatenate(G)
    A, T, GID = np.concatenate(A).astype(np.int64), np.concatenate(T), np.concatenate(GID)
    print(f'{args.pool} {len(keys)} 位候選、{len(np.unique(GID))} 盤、{len(A):,} 個局面；建輸入 {time.time() - t0:.0f} 秒', flush=True)
    LP = np.zeros((len(SETTINGS), len(A)), np.float32)
    with torch.no_grad():
        for si, (name, _, m) in enumerate(SETTINGS):
            mt = torch.from_numpy(m[None]).to(dev)
            for s in range(0, len(A), args.bs):
                b = torch.from_numpy(B[s:s + args.bs]).to(dev).float()
                g = torch.from_numpy(G[s:s + args.bs]).to(dev)
                n = len(b)
                o = model(b, g, input_meta=mt.expand(n, -1).contiguous())
                logits = model.postprocess_output(o)[0][0][:, 0, :361].float()
                logits[(b[:, 1] + b[:, 2] + b[:, 6]).reshape(n, 361) > 0] = -1e9
                ls = torch.log_softmax(logits, -1)
                a = torch.from_numpy(A[s:s + args.bs]).to(dev)
                LP[si, s:s + n] = ls[torch.arange(n, device=dev), a].cpu().numpy()
            print(f'{name:14s} 平均 log 機率 {LP[si].mean():.4f}（{time.time() - t0:.0f} 秒）', flush=True)
    np.savez(args.out, LP=LP, turns=T, gid=GID, key=idx.key.values[GID], color=idx.color.values[GID],
             names=np.array([s[0] for s in SETTINGS]), kinds=np.array([s[1] for s in SETTINGS]))
    print(f'存檔 {args.out}，共 {time.time() - t0:.0f} 秒')


if __name__ == '__main__':
    main()
