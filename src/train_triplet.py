"""官方 baseline 訓練（Triplet Loss），改寫成 Windows 可用多進程、並從快取讀資料。
超參數與官方 notebook 相同：batch 100、lr 1e-4、margin 0.5、5 epoch × 15,000 步、seed 42。
用法: python -I src/train_triplet.py --cache <dir> --split <json> --out <dir> [--all]
  --split 指定的模擬考玩家會從訓練中排除；加 --all 則用全部玩家訓練（正式上傳用）。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset

from cache import NB, baseline_windows, load_cache
from evaluate import evaluate
from network import GoPlayerResNet


class TripletBatches(IterableDataset):
    """每次產生一整個 batch 的 (anchor, positive, negative)。取樣方式同官方：
    挑兩位不同玩家 → 正例玩家挑兩盤不同的棋 → 每盤隨機取一手的窗口。"""

    def __init__(self, cache_dir, total, game_first, game_wcount, game_black, ptr, games,
                 batch_size, batches_per_worker, seed):
        self.cache_dir, self.total = cache_dir, total
        self.first, self.wcount, self.black = game_first, game_wcount, game_black
        self.ptr, self.games = ptr, games
        self.B, self.n, self.seed = batch_size, batches_per_worker, seed
        self.epoch = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        states = np.memmap(os.path.join(self.cache_dir, 'states.u8'), np.uint8, 'r', shape=(self.total, 2, NB))
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        self.epoch += 1
        nP, B = len(self.ptr) - 1, self.B
        for _ in range(self.n):
            pp = rng.integers(nP, size=B)
            npl = rng.integers(nP - 1, size=B)
            npl += npl >= pp
            cnt = self.ptr[pp + 1] - self.ptr[pp]
            a = rng.integers(cnt)
            p = rng.integers(cnt - 1)
            p += p >= a
            ga = self.games[self.ptr[pp] + a]
            gp = self.games[self.ptr[pp] + p]
            ncnt = self.ptr[npl + 1] - self.ptr[npl]
            gn = self.games[self.ptr[npl] + rng.integers(ncnt)]
            out = []
            for g in (ga, gp, gn):
                pos = self.first[g] + 2 * rng.integers(self.wcount[g])
                out.append(torch.from_numpy(baseline_windows(states, pos, self.black[g])))
            yield tuple(out)


def build_index(idx, exclude, min_games=2):
    is_b = (idx.color == 'B').values
    n = idx.n_moves.values.astype(np.int64)
    start = np.where(is_b, 8, 7)
    wcount = np.maximum(0, (n - 1 - start) // 2 + 1)
    first = idx.offset.values.astype(np.int64) + start
    usable = (idx.ok.values == 1) & (wcount > 0) & ~idx.player_id.isin(exclude).values
    sub = pd.DataFrame({'g': np.arange(len(idx))[usable], 'p': idx.player_id.values[usable]})
    vc = sub.p.value_counts()
    sub = sub[sub.p.isin(vc[vc >= min_games].index)].sort_values(['p', 'g'])
    codes, _ = pd.factorize(sub.p, sort=True)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(codes))]).astype(np.int64)
    return first, wcount, is_b, ptr, sub.g.values.astype(np.int64), len(ptr) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--steps', type=int, default=15000)
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--margin', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eval_windows', type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')

    idx, states, _ = load_cache(args.cache)
    with open(args.split, encoding='utf-8') as f:
        split = json.load(f)
    exclude = set() if args.all else set(split['heldout_players'])
    first, wcount, is_b, ptr, games, nP = build_index(idx, exclude)
    print(f'訓練玩家 {nP:,} 位, {len(games):,} 盤（排除模擬考玩家 {len(exclude)} 位）', flush=True)

    ds = TripletBatches(args.cache, len(states), first, wcount, is_b, ptr, games,
                        args.batch, args.steps // args.workers + 2, args.seed)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=True, pin_memory=True)

    model = GoPlayerResNet().to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr)
    crit = torch.nn.TripletMarginLoss(margin=args.margin, p=2, reduction='mean')
    print('參數量 {:,}'.format(sum(p.numel() for p in model.parameters())), flush=True)

    history, best = [], float('inf')
    for epoch in range(args.epochs):
        model.train()
        t0, run, steps = time.time(), 0.0, 0
        for a, p, n in loader:
            x = torch.cat([a, p, n], 0).to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ea, ep, en = model(x.float()).split(a.size(0))
                loss = crit(ea, ep, en)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item()
            steps += 1
            if steps % 1000 == 0:
                el = time.time() - t0
                print(f'  ep{epoch + 1} step {steps:,} loss {run / steps:.4f} | {el / 60:.1f} 分, '
                      f'本 epoch 預估剩 {el / steps * (args.steps - steps) / 60:.1f} 分', flush=True)
            if steps >= args.steps:
                break
        avg = run / max(steps, 1)
        torch.save(model.state_dict(), os.path.join(args.out, f'epoch_{epoch + 1}.pth'))
        if avg < best:
            best = avg
            torch.save(model.state_dict(), os.path.join(args.out, 'best_model.pth'))
        rec = {'epoch': epoch + 1, 'loss': avg, 'minutes': (time.time() - t0) / 60}
        if not args.all and args.eval_windows > 0:
            t1 = time.time()
            res, _ = evaluate(model, idx, states, split, device, max_windows=args.eval_windows)
            rec.update({f'val_{m}': v[0] for m, v in res.items()})
            rec['eval_minutes'] = (time.time() - t1) / 60
        history.append(rec)
        print('Epoch', json.dumps(rec, ensure_ascii=False), flush=True)
        pd.DataFrame(history).to_csv(os.path.join(args.out, 'history.csv'), index=False)
    print('訓練完成', flush=True)


if __name__ == '__main__':
    main()
