"""第三批 B（runs/kgtrain_more72s1_res）的救回：11/16 凌晨重開機時抽到約 72,000／93,927 盤就被中斷，emb.npy 已經寫了一大段，
但 meta.npz 要到最後才存，所以沒有。emb.npy 是照盤的順序一段一段寫進去的（kg_trunk_train.py 的 flush），每盤佔的列數只由棋譜決定
（目標玩家第 7 手以後的每一手，stride 1），所以不必重播就能算出每盤在 emb 裡的起訖列。這支程式：
1. 用和 kg_trunk_train.py（--more_from 模式）完全相同的挑法重算 93,927 盤的順序，核對玩家數、盤數、手數上限和 emb.npy 的大小；
2. 從棋譜算每盤的手數編號 k，累加成每盤的起訖列；
3. 從尾端往回找最後一列非零的位置，取「整盤都寫完」的前 N 盤；統計這一段的全零列數，和完整抽完的第三批 A 比；
4. 抽 30 盤（開頭、中段、最後 10 盤）實際重播，用同一個模型重算殘差，和 emb 裡存的列比：手數編號要完全相同、數值相對差要很小；
   另把其中一盤錯開一列再比一次，確認這個核對抓得到對不齊；
5. 都通過才寫 meta.npz（只含前 N 盤；欄位和 kg_trunk_train.py 相同，另加 salvaged_games、total_games），剩下的盤用 kg_trunk_train.py --skip N 補抽。
用法: python -I -X utf8 experiments/excl/salvage_more72.py
"""
import json
import sys
import time

sys.path.insert(0, 'experiments')
import numpy as np
import torch

import kg_trunk_train as KT  # noqa: E402
from kg_torch import load_cache, load_model, profile_meta  # noqa: E402
from kg_trunk_resid import run_batch as run_batch_resid  # noqa: E402

R = 'runs/'
OUT = R + 'kgtrain_more72s1_res'
MORE_FROM = [R + f'kgtrain_{n}/meta.npz' for n in ['p3000g8s1_res', 'p4000g8s1_res', 'more16s1_res', 'more40s1_res']]
SEED, PLAYERS, GAMES, MIN_MORE, K_FROM = 13, 7000, 32, 8, 7
CH = 100_000


def pick_rows(idx):
    """和 kg_trunk_train.py 的 --more_from 分支相同（第三批 B 沒有 --include_held、沒有 --exclude_from）。"""
    with open('data/split/val_v1.json', encoding='utf-8') as f:
        held = set(json.load(f)['heldout_players'])
    used = set()
    good = idx[(idx.ok == 1) & (idx.alternating == 1) & (idx.hd <= 1) & (idx.n_moves >= 60) & ~idx.player_id.isin(held)
               & ~idx.player_id.astype(str).isin(used)]
    done_rows = set()
    for p in MORE_FROM:
        with np.load(p, allow_pickle=False) as m:
            done_rows |= set(np.unique(m['row']).tolist())
    same = set(idx.player_id.astype(str).values[sorted(done_rows)])
    good = good[good.player_id.astype(str).isin(same) & ~good.index.isin(sorted(done_rows))]
    cnt = good.groupby('player_id').size()
    rng = np.random.default_rng(SEED)
    players = rng.permutation(np.sort(cnt.index[cnt >= MIN_MORE].to_numpy()))[:PLAYERS]
    rows = np.sort(np.concatenate([rng.permutation(good.index[good.player_id == p].to_numpy())[:GAMES] for p in players]))
    assert not set(rows.tolist()) & done_rows
    print(f'重算挑法：原本 {len(same):,} 位、{len(done_rows):,} 盤；{len(players):,} 位、{len(rows):,} 盤', flush=True)
    return players, rows


def zero_rows(emb, a, b):
    return sum(int((~np.asarray(emb[s:min(b, s + CH)]).any(1)).sum()) for s in range(a, b, CH))


def main():
    t0 = time.time()
    idx, _, moves = load_cache('data/cache/train')
    players, rows = pick_rows(idx)
    upper = int(((idx.n_moves.values[rows] + 1) // 2).sum())
    emb = np.load(OUT + '/emb.npy', mmap_mode='r')
    print(f'手數上限 {upper:,}；emb.npy 形狀 {emb.shape}', flush=True)
    assert len(players) == 3197 and len(rows) == 93927 and upper == 10492960 and emb.shape == (upper, 1152)

    ks = []
    for r in rows:
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        t = np.flatnonzero((moves[off:off + nm] >= 361) == (idx.color.values[r] == 'W'))
        ks.append(t[t >= K_FROM].astype(np.int16))
    cnt = np.array([len(k) for k in ks], np.int64)
    cum = np.concatenate([[0], np.cumsum(cnt)])
    print(f'全部 {len(rows):,} 盤共 {cum[-1]:,} 手（每盤最少 {cnt.min()} 手）', flush=True)

    end, z = emb.shape[0], -1
    while end > 0:
        a = max(0, end - CH)
        nz = np.flatnonzero(np.asarray(emb[a:end]).any(1))
        if len(nz):
            z = a + int(nz[-1])
            break
        end = a
    N = int(np.searchsorted(cum, z + 1, side='right') - 1)
    print(f'最後一列非零在第 {z:,} 列；整盤寫完的有前 {N:,} 盤（到第 {cum[N]:,} 列），'
          f'{"剛好落在盤的結尾" if cum[N] == z + 1 else f"第 {N:,} 盤只寫了一部分，不收"}', flush=True)
    zb = zero_rows(emb, 0, int(cum[N]))
    with np.load(R + 'kgtrain_new48s1_res/meta.npz') as m:
        na = int(m['n'])
    za = zero_rows(np.load(R + 'kgtrain_new48s1_res/emb.npy', mmap_mode='r'), 0, na)
    print(f'全零列：救回段 {zb:,}／{cum[N]:,}；完整抽完的第三批 A {za:,}／{na:,}（{time.time() - t0:.0f} 秒）', flush=True)

    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.35)
    torch.set_num_threads(2)
    model, cfg, _ = load_model(dev, swa=False)
    meta = profile_meta('rank_1d')
    KT._init(cfg, 1, K_FROM)
    rng = np.random.default_rng(2026)
    pick = np.unique(np.concatenate([np.arange(5), rng.choice(N - 10, 15, replace=False), np.arange(N - 10, N)]))
    worst, shifted = 0.0, None
    for g in pick:
        r, b8, globs, acts, turns = KT._work(rows[g])
        assert b8 is not None, f'第 {g} 盤無法重播'
        assert np.array_equal(turns, ks[g]), f'第 {g} 盤的手數編號和棋譜算的不同'
        e = np.concatenate([np.concatenate(run_batch_resid(model, meta, b8[s:s + 256], globs[s:s + 256], acts[s:s + 256], dev, KT.LAYERS), 1)
                            for s in range(0, len(acts), 256)]).astype(np.float16).astype(np.float32)
        st = np.asarray(emb[cum[g]:cum[g + 1]], dtype=np.float32)
        worst = max(worst, float(np.abs(e - st).max() / (np.abs(st).max() + 1e-9)))
        if shifted is None:
            sh = np.asarray(emb[cum[g] + 1:cum[g + 1] + 1], dtype=np.float32)
            shifted = float(np.abs(e - sh).max() / (np.abs(sh).max() + 1e-9))
    print(f'重播重算 {len(pick)} 盤（含最後 10 盤）：手數編號全部相同；最大相對差 {worst:.1e}（錯開一列時 {shifted:.2f}）', flush=True)
    assert worst < 1e-2 < shifted

    row = np.repeat(rows[:N].astype(np.int64), cnt[:N])
    np.savez(OUT + '/meta.npz', row=row, k=np.concatenate(ks[:N]), n=int(cum[N]), player=idx.player_id.values[row].astype(str),
             players=players.astype(str), layers=np.array(KT.LAYERS), profile='rank_1d', bad_rows=np.array([], np.int64), resid=True,
             salvaged_games=N, total_games=len(rows))
    print(f'已寫 meta.npz：前 {N:,} 盤、{cum[N]:,} 手；剩 {len(rows) - N:,} 盤（{cum[-1] - cum[N]:,} 手）要補抽，用 --skip {N}；'
          f'共 {(time.time() - t0) / 60:.1f} 分', flush=True)


if __name__ == '__main__':
    main()
