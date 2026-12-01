"""KataGo 人類模型主幹的中間層特徵（目標玩家每一手實際落點那一格），一次重播抽好幾層，每層存一個 runs/win 格式的 npz。
重播與輸入和 experiments/kg_trunk.py 完全相同（直接用它的 _init／_work），差別只在 ExtraOutputs 取哪幾層（例如 trunk_after_block5、trunk_after_block11）。
experiments/kg_trunk.py 不動（第十三版以後的正式特徵 runs/win/kg_r1d.npz 由它產生）。
用法: python -I -X utf8 experiments/kg_trunk_layers.py --layers trunk_after_block5,trunk_after_block11 --out_prefix runs/win/kg_r1d [--profile rank_1d] [--workers 12] [--mem 0.35]
輸出: <out_prefix>_<層的短名>.npz，短名 b5、b11…（emb、row、k、key、ckpt、profile、layer；格式同 kg_trunk.py 的輸出，但沒有 lp／ent／pmax）
"""
import argparse
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_trunk import CKPT, _init, _work, load_cache, load_model, profile_meta  # noqa: E402
from katago.train.model_pytorch import ExtraOutputs  # noqa: E402


def short(layer):
    return 'b' + layer.rsplit('block', 1)[1] if 'block' in layer else layer


@torch.no_grad()
def run_batch(model, meta, bins, globs, acts, dev, layers):
    n = len(bins)
    b = torch.from_numpy(bins).to(dev).float()
    g = torch.from_numpy(globs).to(dev)
    eo = ExtraOutputs(layers)
    model(b, g, input_meta=torch.from_numpy(np.repeat(meta[None], n, 0)).to(dev), extra_outputs=eo)
    a = torch.from_numpy(acts.astype(np.int64)).to(dev)
    ar = torch.arange(n, device=dev)
    out = []
    for L in layers:
        t = eo.returned[L].float()
        assert t.dim() == 4 and t.shape[2:] == (19, 19), f'{L} 不是 NCHW：{tuple(t.shape)}'
        out.append(t.flatten(2)[ar, :, a].half().cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', required=True)
    ap.add_argument('--out_prefix', required=True)
    ap.add_argument('--profile', default='rank_1d')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--mem', type=float, default=0.35)
    args = ap.parse_args()
    layers = args.layers.split(',')
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.set_num_threads(2)
    model, cfg, _ = load_model(dev, swa=False)
    meta = profile_meta(args.profile)
    idx = load_cache('data/cache/tests_1111')[0]
    rows = np.arange(len(idx))
    print(f'{len(rows):,} 盤，段位設定 {args.profile}，層 {layers}，{args.workers} 個程序建輸入', flush=True)
    out = {L: [] for L in layers}
    out_row, out_k = [], []
    buf = {k: [] for k in ['bins', 'globs', 'acts', 'row', 'k']}
    nbuf, bad, t0, done = 0, [], time.time(), 0

    def flush():
        nonlocal nbuf
        if not nbuf:
            return
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        for s in range(0, len(cat['acts']), args.bs):
            sl = slice(s, s + args.bs)
            for L, e in zip(layers, run_batch(model, meta, cat['bins'][sl], cat['globs'][sl], cat['acts'][sl], dev, layers)):
                out[L].append(e)
        out_row.append(cat['row'])
        out_k.append(cat['k'])
        for v in buf.values():
            v.clear()
        nbuf = 0

    with Pool(args.workers, initializer=_init, initargs=(cfg, 'self')) as pool:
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
            if done % 1000 == 0:
                el = time.time() - t0
                print(f'  {done:,}/{len(rows):,} 盤，{el / 60:.1f} 分，預估剩 {el / done * (len(rows) - done) / 60:.1f} 分', flush=True)
        flush()
    row = np.concatenate(out_row)
    kk = np.concatenate(out_k)
    assert (np.diff(row) >= 0).all()
    for L in layers:
        path = f'{args.out_prefix}_{short(L)}.npz'
        np.savez(path, emb=np.concatenate(out[L]), row=row, k=kk, key=idx.key.to_numpy(dtype=str), ckpt=CKPT,
                 profile=args.profile, layer=L, bad_rows=np.array(bad, np.int64))
        print('已存', path, flush=True)
    print(f'完成：{len(row):,} 手、{len(rows) - len(bad):,} 盤（無法重播 {len(bad)} 盤），耗時 {(time.time() - t0) / 60:.1f} 分', flush=True)


if __name__ == '__main__':
    main()
