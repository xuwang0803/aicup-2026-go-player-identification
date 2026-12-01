"""KataGo 人類模型（PyTorch 版，experiments/kg_torch.py）在新題棋局目標玩家每一手的主幹特徵：trunkfinal 在實際落點那一格（384 維）。
存成和 experiments/embed_windows.py 相同的 runs/win 格式（emb、row、k、key、ckpt；row 由小到大），selftest_head.py 可以直接拿來練候選分類頭。
另存同一個段位設定下實際落點的 log 機率、策略熵、最高機率（lp、ent、pmax），之後當每手的難度或權重用。
段位設定固定一個（預設 rank_1d），規則與貼目同 experiments/katago_feats.py。CPU 多程序建輸入，主程序用顯示卡跑模型（限用 15% 記憶體，不影響同時在跑的訓練）。
用法: python -I -X utf8 experiments/kg_trunk.py --out runs/win/kg_r1d.npz [--profile rank_1d] [--workers 6] [--limit 0] [--side self|opp]
（--side opp：取對手那一邊的每一手；預設 self 和 11/13 第一次抽的 kg_r1d.npz 相同）
"""
import argparse
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_torch import CKPT, Features, load_cache, load_model, profile_meta, replay  # noqa: E402
from katago.train.model_pytorch import ExtraOutputs  # noqa: E402

_W = {}


def _init(cfg, side):
    idx, _, moves = load_cache('data/cache/tests_1111')
    _W.update(idx=idx, moves=moves, feat=Features(cfg, 19), side=side)


def _work(r):
    idx, moves = _W['idx'], _W['moves']
    off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
    m = moves[off:off + nm].astype(np.int64)
    komi = 0.5 if int(idx.hd.values[r]) == 1 else 6.5
    try:
        bins, globs, acts, turns = replay(m, (idx.color.values[r] == 'W') != (_W['side'] == 'opp'), komi, _W['feat'])
    except AssertionError:
        return r, None, None, None, None
    b8 = bins.astype(np.uint8)
    assert np.array_equal(b8, bins), '輸入平面不是 0／1'
    return r, b8, globs.astype(np.float32), acts.astype(np.int16), turns.astype(np.int16)


@torch.no_grad()
def run_batch(model, meta, bins, globs, acts, dev):
    n = len(bins)
    b = torch.from_numpy(bins).to(dev).float()
    g = torch.from_numpy(globs).to(dev)
    eo = ExtraOutputs(['trunkfinal'])
    o = model(b, g, input_meta=torch.from_numpy(np.repeat(meta[None], n, 0)).to(dev), extra_outputs=eo)
    logits = model.postprocess_output(o)[0][0][:, 0, :].float()
    illegal = torch.cat([(b[:, 1] + b[:, 2] + b[:, 6]).reshape(n, 361) > 0, torch.zeros(n, 1, dtype=torch.bool, device=dev)], 1)
    logits[illegal] = -1e9
    lsm = torch.log_softmax(logits, -1)
    a = torch.from_numpy(acts.astype(np.int64)).to(dev)
    ar = torch.arange(n, device=dev)
    lp = lsm[ar, a]
    p = lsm.exp()
    ent = -(p * lsm.clamp(min=-30)).sum(-1)
    pmax = p.max(-1).values
    tr = eo.returned['trunkfinal'].float().flatten(2)  # [n, 384, 361]
    emb = tr[ar, :, a]
    return (emb.half().cpu().numpy(), lp.half().cpu().numpy(), ent.half().cpu().numpy(), pmax.half().cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--profile', default='rank_1d')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--side', default='self', choices=['self', 'opp'])  # opp：改取對手那一邊的每一手
    args = ap.parse_args()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.15)
    torch.set_num_threads(2)
    model, cfg, _ = load_model(dev, swa=False)
    meta = profile_meta(args.profile)
    idx = load_cache('data/cache/tests_1111')[0]
    rows = np.arange(len(idx))[:args.limit or None]
    print(f'{len(rows):,} 盤，段位設定 {args.profile}，{args.workers} 個程序建輸入', flush=True)
    out = {k: [] for k in ['emb', 'lp', 'ent', 'pmax', 'row', 'k']}
    buf = {k: [] for k in ['bins', 'globs', 'acts', 'row', 'k']}
    nbuf, bad, t0, done = 0, [], time.time(), 0

    def flush():
        nonlocal nbuf
        if not nbuf:
            return
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        for s in range(0, len(cat['acts']), args.bs):
            sl = slice(s, s + args.bs)
            e, lp, ent, pm = run_batch(model, meta, cat['bins'][sl], cat['globs'][sl], cat['acts'][sl], dev)
            for k, v in zip(['emb', 'lp', 'ent', 'pmax'], [e, lp, ent, pm]):
                out[k].append(v)
        out['row'].append(cat['row'])
        out['k'].append(cat['k'])
        for v in buf.values():
            v.clear()
        nbuf = 0

    with Pool(args.workers, initializer=_init, initargs=(cfg, args.side)) as pool:
        for r, bins, globs, acts, turns in pool.imap(_work, rows, chunksize=4):
            done += 1
            if bins is None:
                bad.append(int(r))
                continue
            for k, v in zip(['bins', 'globs', 'acts', 'k'], [bins, globs, acts, turns]):
                buf[k].append(v)
            buf['row'].append(np.full(len(acts), r, np.int32))
            nbuf += len(acts)
            if nbuf >= 8 * args.bs:
                flush()
            if done % 500 == 0:
                el = time.time() - t0
                print(f'  {done:,}/{len(rows):,} 盤，{el / 60:.1f} 分，預估剩 {el / done * (len(rows) - done) / 60:.1f} 分', flush=True)
        flush()
    res = {k: np.concatenate(v) for k, v in out.items()}
    assert (np.diff(res['row']) >= 0).all()
    np.savez(args.out, emb=res['emb'], row=res['row'], k=res['k'], lp=res['lp'], ent=res['ent'], pmax=res['pmax'],
             key=idx.key.to_numpy(dtype=str)[:len(idx)], ckpt=CKPT, profile=args.profile, side=args.side, bad_rows=np.array(bad, np.int64))
    print(f'完成：{len(res["row"]):,} 手、{len(rows) - len(bad):,} 盤（無法重播 {len(bad)} 盤），耗時 {(time.time() - t0) / 60:.1f} 分；'
          f'已存到 {args.out}', flush=True)


if __name__ == '__main__':
    main()
