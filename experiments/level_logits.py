"""等級分類模型（src/train_v2.py --level）的每盤等級 logits：目標玩家從第 7 手起每個窗口的向量取平均，再過分類頭。
窗口取法和 experiments/embed_windows.py 相同。輸出 runs/level/<資料夾>.npz：
  tests：新題測試集每盤 10 維 logits（列號同 data/cache/tests_1111）
  held、held_player、held_lab：保留玩家（val_v1）每人最多 N 盤的 logits、玩家編號、等級
並印保留玩家的每盤正確率、相差一級內的比例、校正溫度。
用法: python -I experiments/level_logits.py <runs 底下的模型資料夾> [每位保留玩家幾盤，預設 30]
"""
import json
import os
import sys
import time

sys.path.insert(0, 'src')
import numpy as np
import torch
import torch.nn.functional as F

from cache import load_cache, positions_by_color
from model_v2 import StyleNetV2, v2_windows
from train_v2 import RANKS


@torch.no_grad()
def game_logits(model, head, cache, rows, device, batch=4096):
    idx, states, moves = load_cache(cache)
    off, nm, isb = idx.offset.values.astype(np.int64), idx.n_moves.values, (idx.color == 'B').values
    pos = [positions_by_color(moves, int(off[r]), int(nm[r]), bool(isb[r]), min_k=7) for r in rows]
    gid = np.concatenate([np.full(len(p), i, np.int64) for i, p in enumerate(pos)])
    pos = np.concatenate(pos)
    r_of = np.asarray(rows)[gid]
    kk = pos - off[r_of]
    acc = torch.zeros(len(rows), 256, device=device, dtype=torch.float64)
    for s in range(0, len(pos), batch):
        sl = slice(s, s + batch)
        x, pt = v2_windows(states, moves, pos[sl], isb[r_of[sl]])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = model(torch.from_numpy(x).to(device).float(), torch.from_numpy(pt).to(device),
                      torch.from_numpy(kk[sl]).to(device)).float()
        acc.index_add_(0, torch.from_numpy(gid[sl]).to(device), e.double())
    cnt = np.bincount(gid, minlength=len(rows))
    assert (cnt > 0).all(), '有棋局沒有任何窗口'
    mean = (acc / torch.from_numpy(cnt).to(device).double()[:, None]).float()
    return head(mean).double().cpu().numpy()


def main(folder, n_held=30):
    device = torch.device('cuda')
    with open(f'runs/{folder}/args.json') as f:
        a = json.load(f)
    model = StyleNetV2(a['channels'], a['blocks'])
    model.load_state_dict(torch.load(f'runs/{folder}/final.pth', map_location='cpu'))
    model = model.to(device).eval()
    head = torch.nn.Linear(256, len(RANKS))
    head.load_state_dict(torch.load(f'runs/{folder}/level_head.pth', map_location='cpu'))
    head = head.to(device).eval()
    t0 = time.time()

    tidx = load_cache('data/cache/tests_1111')[0]
    tests = game_logits(model, head, 'data/cache/tests_1111', np.arange(len(tidx)), device)

    idx = load_cache('data/cache/train')[0]
    with open('data/split/val_v1.json', encoding='utf-8') as f:
        held_players = sorted(json.load(f)['heldout_players'])
    rng = np.random.default_rng(0)
    ok = (idx.ok.values == 1) & (idx.n_moves.values >= 9)
    rows, who = [], []
    for i, p in enumerate(held_players):
        g = np.where((idx.player_id.values == p) & ok)[0]
        g = np.sort(rng.choice(g, min(n_held, len(g)), replace=False))
        rows.append(g)
        who.append(np.full(len(g), i))
    rows, who = np.concatenate(rows), np.concatenate(who)
    lab = idx['rank'].map({r: i for i, r in enumerate(RANKS)}).values[rows].astype(np.int64)
    held = game_logits(model, head, 'data/cache/train', rows, device)

    os.makedirs('runs/level', exist_ok=True)
    out = f'runs/level/{folder}.npz'
    np.savez(out, tests=tests.astype(np.float32), key=tidx.key.to_numpy(dtype=str), held=held.astype(np.float32),
             held_player=who, held_lab=lab, held_rows=rows)
    print(f'{folder}：測試 {len(tests):,} 盤、保留玩家 {len(held_players)} 位 {len(rows):,} 盤，耗時 {(time.time() - t0) / 60:.1f} 分；已存到 {out}')

    L = torch.from_numpy(held)
    y = torch.from_numpy(lab)
    pred = L.argmax(1)
    print(f'保留玩家每盤：正確率 {(pred == y).double().mean():.4f}、相差一級內 {((pred - y).abs() <= 1).double().mean():.4f}、'
          f'交叉熵 {F.cross_entropy(L, y):.4f}（均勻猜 {np.log(10):.4f}）')
    for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        print(f'  溫度 {T}: 交叉熵 {F.cross_entropy(L / T, y):.4f}')
    lp = F.log_softmax(L, 1).numpy()
    P = np.zeros((len(held_players), len(RANKS)))
    np.add.at(P, who, lp)
    plab = np.zeros(len(held_players), np.int64)
    plab[who] = lab
    pp = P.argmax(1)
    print(f'保留玩家每人（{n_held} 盤 log 機率相加）：正確率 {(pp == plab).mean():.4f}、相差一級內 {(np.abs(pp - plab) <= 1).mean():.4f}')
    conf = np.zeros((10, 10), np.int64)
    np.add.at(conf, (lab, pred.numpy()), 1)
    print('每盤混淆矩陣（列＝真實等級 ' + '／'.join(RANKS) + '，欄＝預測）：')
    for r, c in zip(RANKS, conf):
        print(f'  {r:>2} ' + ' '.join(f'{v:5d}' for v in c))


if __name__ == '__main__':
    main(sys.argv[1], *(int(x) for x in sys.argv[2:3]))
