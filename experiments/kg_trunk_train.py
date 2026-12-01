"""訓練集（data/cache/train）的 KataGo 主幹特徵，給「認人轉換層」用：抽一部分訓練玩家（排除 val_v1.json 的保留玩家），
每人幾盤，目標玩家每一手在實際落點的第 6、12 層與最後一層特徵（trunk_after_block5、trunk_after_block11、trunkfinal），串成 1152 維。
重播、輸入、段位設定、模型都和新題的 experiments/kg_trunk.py、kg_trunk_layers.py 相同（同一個 replay 與 load_model），
只是快取換成訓練集、目標顏色用訓練索引的 color。邊抽邊寫進 .npy（memmap），不在記憶體裡堆全部。
輸出資料夾：emb.npy（手數×1152，float16）、meta.npz（row、k、player、game_row、players）。
用法: python -I -X utf8 experiments/kg_trunk_train.py --out_dir runs/kgtrain_p3000g8 [--players 3000] [--games 8] [--workers 12]
--resid：改存「選擇殘差」（實際落點特徵 − 策略加權期望特徵，算法同 experiments/kg_trunk_resid.py），其他（玩家、盤、手的挑法）完全相同。
--profile／--layers：換段位設定或要存的層（預設 rank_1d 與上面三層，和原本相同；emb 寬度＝384×層數），玩家、盤、手的挑法不受影響。
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_torch import Board, Features, GameState, load_cache, load_model, profile_meta  # noqa: E402
from kg_trunk_layers import run_batch  # noqa: E402
from kg_trunk_resid import run_batch as run_batch_resid  # noqa: E402

LAYERS = ['trunk_after_block5', 'trunk_after_block11', 'trunkfinal']
_W = {}


def replay_stride(m, target_w, komi, features, stride=1, k_from=0):
    """和 kg_torch.replay 相同，但只為「手數 ≥ k_from、且是目標玩家第 0、stride、2·stride… 手」建輸入（建輸入最花時間，其他手照樣重播）。
    stride=1、k_from=0 時和 kg_torch.replay 完全相同。"""
    rules = dict(GameState.RULES_JAPANESE, whiteKomi=komi)
    gs = GameState(19, rules)
    bins, globs, acts, turns = [], [], [], []
    j = 0
    for t, v in enumerate(m):
        isw = v >= 361
        pt = int(v) % 361
        row, col = pt // 19, pt % 19
        pla = Board.WHITE if isw else Board.BLACK
        assert gs.board.pla == pla, '棋局不是黑白交替'
        if isw == target_w and t >= k_from:
            if j % stride == 0:
                b, g = gs.get_input_features(features)
                bins.append(b[0])
                globs.append(g[0])
                acts.append((18 - row) * 19 + col)
                turns.append(t)
            j += 1
        gs.play(pla, gs.board.loc(col, 18 - row))
    return np.stack(bins), np.stack(globs), np.array(acts), np.array(turns)


def _init(cfg, stride, k_from):
    idx, _, moves = load_cache('data/cache/train')
    _W.update(idx=idx, moves=moves, feat=Features(cfg, 19), stride=stride, k_from=k_from)


def _work(r):
    idx, moves = _W['idx'], _W['moves']
    off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
    m = moves[off:off + nm].astype(np.int64)
    komi = 0.5 if int(idx.hd.values[r]) == 1 else 6.5
    try:
        bins, globs, acts, turns = replay_stride(m, idx.color.values[r] == 'W', komi, _W['feat'], _W['stride'], _W['k_from'])
    except AssertionError:
        return r, None, None, None, None
    b8 = bins.astype(np.uint8)
    assert np.array_equal(b8, bins)
    return r, b8, globs.astype(np.float32), acts.astype(np.int16), turns.astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--players', type=int, default=3000)
    ap.add_argument('--games', type=int, default=8)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--mem', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)  # 目標玩家每隔幾手取一次（2＝每隔一手）
    ap.add_argument('--k_from', type=int, default=0)  # 從第幾手起才取（轉換層只用第 7 手以後）
    ap.add_argument('--exclude_from', default='')  # 逗號分隔的 meta.npz：排除這些已抽過的玩家
    ap.add_argument('--resid', action='store_true')  # 存選擇殘差而不是實際落點的特徵
    ap.add_argument('--profile', default='rank_1d')  # 段位設定（預設和原本相同）
    ap.add_argument('--layers', default=','.join(LAYERS))  # 要存的層（預設和原本相同的三層）
    ap.add_argument('--more_from', default='')  # 逗號分隔的 meta.npz：只抽這些資料夾裡的玩家、跳過已抽過的盤，每人再抽「最多 --games 盤」（剩餘少於 --min_more 盤的玩家不抽）
    ap.add_argument('--min_more', type=int, default=8)
    ap.add_argument('--new_players', action='store_true')  # 只抽 --exclude_from 以外、至少 --min_more 盤的玩家，每人最多 --games 盤（預設行為不變）
    ap.add_argument('--include_held', action='store_true')  # 不排除 val_v1.json 的保留玩家（預設照舊排除）
    ap.add_argument('--skip', type=int, default=0)  # 跳過挑好的前幾盤、從第 skip 盤接著抽（中斷後補抽用；挑法不變）
    ap.add_argument('--limit', type=int, default=0)  # 和 --skip 搭配：只抽第 skip 盤起的 limit 盤（分段抽、每段各自存檔；0＝抽到最後）
    args = ap.parse_args()
    layers = args.layers.split(',')
    os.makedirs(args.out_dir, exist_ok=False)
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.set_num_threads(2)
    idx = load_cache('data/cache/train')[0]
    with open('data/split/val_v1.json', encoding='utf-8') as f:
        held = set() if args.include_held else set(json.load(f)['heldout_players'])
    used = set()
    for p in filter(None, args.exclude_from.split(',')):
        used |= set(np.load(p, allow_pickle=True)['players'].astype(str))
    good = idx[(idx.ok == 1) & (idx.alternating == 1) & (idx.hd <= 1) & (idx.n_moves >= 60) & ~idx.player_id.isin(held)
               & ~idx.player_id.astype(str).isin(used)]
    print(f'排除保留玩家 {len(held)} 位、已抽過的玩家 {len(used)} 位', flush=True)
    if args.more_from:  # 同一批玩家多抽幾盤（跳過已抽過的盤）
        same, done_rows = set(), set()
        for p in args.more_from.split(','):
            with np.load(p, allow_pickle=False) as m:
                done_rows |= set(np.unique(m['row']).tolist())
        same = set(idx.player_id.astype(str).values[sorted(done_rows)])
        good = good[good.player_id.astype(str).isin(same) & ~good.index.isin(sorted(done_rows))]
        cnt = good.groupby('player_id').size()
        rng = np.random.default_rng(args.seed)
        players = rng.permutation(np.sort(cnt.index[cnt >= args.min_more].to_numpy()))[:args.players]
        rows = np.sort(np.concatenate([rng.permutation(good.index[good.player_id == p].to_numpy())[:args.games] for p in players]))
        assert not set(rows.tolist()) & done_rows
        print(f'同一批玩家多抽：原本 {len(same):,} 位、{len(done_rows):,} 盤；剩餘至少 {args.min_more} 盤的 {len(players):,} 位各再抽最多 {args.games} 盤', flush=True)
    elif args.new_players:  # 沒抽過的玩家，每人最多 --games 盤（剩餘少於 --min_more 盤的不抽）
        cnt = good.groupby('player_id').size()
        rng = np.random.default_rng(args.seed)
        players = rng.permutation(np.sort(cnt.index[cnt >= args.min_more].to_numpy()))[:args.players]
        rows = np.sort(np.concatenate([rng.permutation(good.index[good.player_id == p].to_numpy())[:args.games] for p in players]))
        print(f'新玩家：至少 {args.min_more} 盤的 {len(players):,} 位各抽最多 {args.games} 盤（保留玩家{"也抽" if args.include_held else "照舊排除"}）', flush=True)
    else:
        cnt = good.groupby('player_id').size()
        rng = np.random.default_rng(args.seed)
        players = rng.permutation(np.sort(cnt.index[cnt >= args.games].to_numpy()))[:args.players]
        rows = np.sort(np.concatenate([rng.permutation(good.index[good.player_id == p].to_numpy())[:args.games] for p in players]))
    if args.skip or args.limit:
        end = args.skip + args.limit if args.limit else len(rows)
        print(f'跳過前 {args.skip:,} 盤，抽第 {args.skip:,}～{min(end, len(rows)) - 1:,} 盤（共 {len(rows[args.skip:end]):,} 盤；挑好的共 {len(rows):,} 盤）', flush=True)
        rows = rows[args.skip:end]
    upper = int(((idx.n_moves.values[rows] + 1) // 2).sum())
    print(f'玩家 {len(players):,} 位 × {args.games} 盤 = {len(rows):,} 盤，目標手數上限 {upper:,}；層 {layers}；段位設定 {args.profile}', flush=True)
    model, cfg, _ = load_model(dev, swa=False)
    meta = profile_meta(args.profile)
    emb = np.lib.format.open_memmap(os.path.join(args.out_dir, 'emb.npy'), mode='w+', dtype=np.float16, shape=(upper, 384 * len(layers)))
    out_row, out_k, pos = [], [], 0
    buf = {k: [] for k in ['bins', 'globs', 'acts', 'row', 'k']}
    nbuf, bad, t0, done = 0, [], time.time(), 0

    def flush():
        nonlocal nbuf, pos
        if not nbuf:
            return
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        for s in range(0, len(cat['acts']), args.bs):
            sl = slice(s, s + args.bs)
            parts = (run_batch_resid if args.resid else run_batch)(model, meta, cat['bins'][sl], cat['globs'][sl], cat['acts'][sl], dev, layers)
            e = np.concatenate(parts, 1)
            emb[pos:pos + len(e)] = e
            pos += len(e)
        out_row.append(cat['row'])
        out_k.append(cat['k'])
        for v in buf.values():
            v.clear()
        nbuf = 0

    with Pool(args.workers, initializer=_init, initargs=(cfg, args.stride, args.k_from)) as pool:
        for r, bins, globs, acts, turns in pool.imap(_work, rows, chunksize=4):
            done += 1
            if bins is None:
                bad.append(int(r))
                continue
            for k, v in zip(['bins', 'globs', 'acts', 'k'], [bins, globs, acts, turns]):
                buf[k].append(v)
            buf['row'].append(np.full(len(acts), r, np.int64))
            nbuf += len(acts)
            if nbuf >= 8 * args.bs:
                flush()
            if done % 2000 == 0:
                el = time.time() - t0
                print(f'  {done:,}/{len(rows):,} 盤，{el / 60:.1f} 分，預估剩 {el / done * (len(rows) - done) / 60:.1f} 分', flush=True)
        flush()
    emb.flush()
    row = np.concatenate(out_row)
    np.savez(os.path.join(args.out_dir, 'meta.npz'), row=row, k=np.concatenate(out_k), n=pos,
             player=idx.player_id.values[row].astype(str), players=players.astype(str), layers=np.array(layers), profile=args.profile, bad_rows=np.array(bad, np.int64),
             resid=args.resid)
    print(f'完成：{pos:,} 手（上限 {upper:,}）、{len(rows) - len(bad):,} 盤（無法重播 {len(bad)} 盤），耗時 {(time.time() - t0) / 60:.1f} 分', flush=True)


if __name__ == '__main__':
    main()
