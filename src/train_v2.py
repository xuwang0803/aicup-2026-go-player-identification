"""訓練改良版棋風模型 v2（AAM-softmax，對象為「同一人隨機 M 手」的平均向量）。
用法: python -I src/train_v2.py --cache <dir> --split <json> --out <dir> [--all] [--steps 12000]
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from cache import NB, load_cache
from evaluate import evaluate
from model_v2 import AAMSoftmax, StyleNetV2, v2_windows
from train_triplet import build_index

RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']  # 訓練集的 10 個等級（同 src/data_stats.py）


class SegmentBatches(IterableDataset):
    """每個 batch：P 位不同玩家，每人隨機 M 手（來自該玩家的隨機棋局）。"""

    def __init__(self, cache_dir, total, first, wcount, is_b, offset, ptr, games, P, M, n_batches, seed, nb=None,
                 same_game=False, xcolor=False):
        self.cache_dir, self.total = cache_dir, total
        self.first, self.wcount, self.is_b, self.offset = first, wcount, is_b, offset
        self.ptr, self.games = ptr, games
        self.P, self.M, self.n, self.seed = P, M, n_batches, seed
        self.nb = nb  # 每位玩家的執黑盤數（games 已按「執白在前、執黑在後」排好）；None＝不分顏色
        self.same_game = same_game  # True：每段 M 手都來自同一盤（練「單一盤就認得出人」）
        self.xcolor = xcolor  # True：P/2 位玩家各取一盤黑、一盤白（前半段黑、後半段白），只抽兩色都有的玩家
        if xcolor:
            self.both = np.where((nb > 0) & (nb < np.diff(ptr)))[0]
        self.epoch = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        states = np.memmap(os.path.join(self.cache_dir, 'states.u8'), np.uint8, 'r', shape=(self.total, 2, NB))
        moves = np.memmap(os.path.join(self.cache_dir, 'moves.i16'), np.int16, 'r', shape=(self.total,))
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        self.epoch += 1
        nP = len(self.ptr) - 1
        for _ in range(self.n):
            y = rng.choice(nP, self.P, replace=False)
            yy = np.repeat(y, self.M)
            if self.xcolor:
                y = self.both[rng.choice(len(self.both), self.P // 2, replace=False)]
                nb = self.nb[y]
                nw = self.ptr[y + 1] - self.ptr[y] - nb
                gb = self.games[self.ptr[y] + nw + rng.integers(nb)]
                gw = self.games[self.ptr[y] + rng.integers(nw)]
                y = np.concatenate([y, y])
                g = np.repeat(np.concatenate([gb, gw]), self.M)
            elif self.same_game:
                g = np.repeat(self.games[self.ptr[y] + rng.integers(self.ptr[y + 1] - self.ptr[y])], self.M)
            elif self.nb is None:
                cnt = self.ptr[yy + 1] - self.ptr[yy]
                g = self.games[self.ptr[yy] + rng.integers(cnt)]
            else:  # 同一段只取一種顏色：兩色都有時各半機率
                nb = self.nb[y]
                nw = self.ptr[y + 1] - self.ptr[y] - nb
                use_b = np.where(nb == 0, False, np.where(nw == 0, True, rng.random(len(y)) < 0.5))
                base = self.ptr[y] + np.where(use_b, nw, 0)
                cnt = np.where(use_b, nb, nw)
                g = self.games[np.repeat(base, self.M) + rng.integers(np.repeat(cnt, self.M))]
            pos = self.first[g] + 2 * rng.integers(self.wcount[g])
            x, pt = v2_windows(states, moves, pos, self.is_b[g])
            k = pos - self.offset[g]
            yield (torch.from_numpy(x), torch.from_numpy(pt), torch.from_numpy(k), torch.from_numpy(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--P', type=int, default=128)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--channels', type=int, default=128)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--eval_every', type=int, default=3000)
    ap.add_argument('--eval_windows', type=int, default=16)
    ap.add_argument('--pure_color', action='store_true')  # 每段 M 手只取同一種顏色的棋局，逼「純執黑」與「純執白」對到同一位玩家
    ap.add_argument('--same_game', action='store_true')  # 每段 M 手都來自同一盤
    ap.add_argument('--max_windows', type=int, default=0)  # 每盤只用前幾個窗口（0＝全部）；17 約等於第 8～40 手，專練開局到序盤
    ap.add_argument('--skip_windows', type=int, default=0)  # 先跳過前幾個窗口再算 max_windows；17＋30 約等於第 41～100 手（中盤專練）
    ap.add_argument('--xcolor', type=float, default=0)  # >0：每人各取一盤黑、一盤白成兩段，另加「同一人黑段對白段」的對比損失，權重為此值（需 --same_game）
    ap.add_argument('--level', action='store_true')  # 改練等級分類：標籤是玩家的等級（10 類），線性分類頭＋交叉熵；分類頭另存 level_head.pth
    args = ap.parse_args()
    assert not (args.pure_color and args.same_game), '--pure_color 與 --same_game 擇一'
    assert not args.xcolor or (args.same_game and args.P % 2 == 0), '--xcolor 需要 --same_game 與偶數 P'

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')

    idx, states, moves = load_cache(args.cache)
    with open(args.split, encoding='utf-8') as f:
        split = json.load(f)
    exclude = set() if args.all else set(split['heldout_players'])
    first, wcount, is_b, ptr, games, nP = build_index(idx, exclude)
    offset = idx.offset.values.astype(np.int64)
    if args.skip_windows:  # 太短的棋局至少留最後一個窗口，取樣時才不會遇到 0 個窗口
        s = np.minimum(args.skip_windows, np.maximum(wcount - 1, 0))
        first, wcount = first + 2 * s, wcount - s
    if args.max_windows:
        wcount = np.minimum(wcount, args.max_windows)
    print(f'訓練玩家 {nP:,} 位, {len(games):,} 盤；每步 {args.P} 人 × {args.M} 手', flush=True)
    nb = None
    if args.pure_color or args.xcolor:
        owner = np.repeat(np.arange(nP), np.diff(ptr))
        games = games[np.lexsort((games, is_b[games], owner))]  # 每位玩家內：執白在前、執黑在後
        nb = np.add.reduceat(is_b[games].astype(np.int64), ptr[:-1])
        print(f'同色分段：兩色都有的玩家 {int(((nb > 0) & (nb < np.diff(ptr))).sum()):,} 位', flush=True)

    ds = SegmentBatches(args.cache, len(states), first, wcount, is_b, offset, ptr, games,
                        args.P, args.M, args.steps // args.workers + 2, args.seed, nb, args.same_game, args.xcolor > 0)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=True, pin_memory=True)

    if args.level:  # 每位玩家的等級（同一人所有棋局同一級）
        plev = pd.Series(idx['rank'].values[games[ptr[:-1]]]).map({r: i for i, r in enumerate(RANKS)}).values
        print(f'等級分類：每級玩家數 {np.bincount(plev, minlength=10).tolist()}', flush=True)
        plev = torch.from_numpy(plev.astype(np.int64)).to(device)

    model = StyleNetV2(args.channels, args.blocks).to(device).to(memory_format=torch.channels_last)
    head = torch.nn.Linear(256, len(RANKS)).to(device) if args.level else AAMSoftmax(256, nP).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    print('參數量 {:,}（不含分類頭）'.format(sum(p.numel() for p in model.parameters())), flush=True)

    hist, step, t0, run_l, run_a = [], 0, time.time(), 0.0, 0.0
    model.train()
    while step < args.steps:
        for x, pt, k, y in loader:
            x = x.to(device, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
            pt, k, y = pt.to(device), k.to(device), y.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model(x, pt, k)
            seg = h.float().view(args.P, args.M, -1).mean(1)
            if args.level:
                lg, lab = head(seg), plev[y]
                loss, acc = F.cross_entropy(lg, lab), (lg.argmax(1) == lab).float().mean()
            else:
                loss, acc = head(seg, y)
            if args.xcolor:  # 同一人黑段（前半）對白段（後半）的對比損失（溫度 0.05），兩個方向平均
                z = F.normalize(seg)
                hP = args.P // 2
                lg = z[:hP] @ z[hP:].T * 20.0
                ar = torch.arange(hP, device=device)
                loss = loss + args.xcolor * 0.5 * (F.cross_entropy(lg, ar) + F.cross_entropy(lg.T, ar))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            step += 1
            run_l += loss.item()
            run_a += acc.item()
            if step % 500 == 0:
                el = time.time() - t0
                print(f'  step {step:,} loss {run_l / 500:.3f} 訓練準確率 {run_a / 500:.3f} lr {sched.get_last_lr()[0]:.2e} | '
                      f'{el / 60:.1f} 分, 預估剩 {el / step * (args.steps - step) / 60:.1f} 分', flush=True)
                run_l = run_a = 0.0
            if step % args.eval_every == 0 or step == args.steps:
                torch.save(model.state_dict(), os.path.join(args.out, f'step_{step}.pth'))
                rec = {'step': step}
                if not args.all and not args.level:
                    for mk in [7, 40]:
                        res, _ = evaluate(model, idx, states, split, device, max_windows=args.eval_windows,
                                          kind='v2', moves=moves, min_k=mk)
                        rec.update({f'val_k{mk}_{m}': round(v[0], 4) for m, v in res.items() if m != 'l2'})
                    model.train()
                hist.append(rec)
                print('評估', json.dumps(rec, ensure_ascii=False), flush=True)
                pd.DataFrame(hist).to_csv(os.path.join(args.out, 'history.csv'), index=False)
            if step >= args.steps:
                break
    torch.save(model.state_dict(), os.path.join(args.out, 'final.pth'))
    if args.level:
        torch.save(head.state_dict(), os.path.join(args.out, 'level_head.pth'))
    print('訓練完成', flush=True)


if __name__ == '__main__':
    main()
