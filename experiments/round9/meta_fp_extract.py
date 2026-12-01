"""第九輪：全量抽情境指紋（meta_fp_probe.py 的設定，可挑子集）。每 1,000 盤存一段，中斷後同指令重跑會跳過已完成的段。
每盤輸出：各設定對參考設定的平均 log 機率差，全部手數＋三段手數（7～59、60～149、150 以後），共 (設定數−1)×4 維。
用法: python -I -X utf8 experiments/round9/meta_fp_extract.py --out_dir runs/round9_1122/meta_fp/full [--kind cand|all] [--settings 名稱,...] [--side self|opp]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/round9')
import numpy as np
import torch

from kg_trunk import _init, _work, load_cache, load_model  # noqa: E402
from meta_fp_probe import SETTINGS  # noqa: E402

PH = [(0, 10000), (7, 60), (60, 150), (150, 10000)]


def game_feats(LP, T, gid, games):
    loc = {g: i for i, g in enumerate(games)}
    inv = np.array([loc[g] for g in gid])
    out = []
    for lo, hi in PH:
        m = (T >= lo) & (T < hi)
        s = np.zeros((len(games), LP.shape[0]))
        c = np.zeros(len(games))
        np.add.at(s, inv[m], LP[:, m].T)
        np.add.at(c, inv[m], 1)
        d = s / np.maximum(c, 1)[:, None]
        d = d[:, 1:] - d[:, :1]
        d[c == 0] = np.nan
        out.append(d)
    return np.concatenate(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--kind', default='cand')
    ap.add_argument('--settings', default='')
    ap.add_argument('--n_pos', type=int, default=40)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--side', default='self', choices=['self', 'opp'])  # opp：取同一盤對手那一邊的手（情境是雙方共用的）
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out_dir, 'parts'), exist_ok=True)
    sets = SETTINGS if not args.settings else [SETTINGS[0]] + [s for s in SETTINGS[1:] if s[0] in args.settings.split(',')]
    assert sets[0][0].startswith('ref')
    t0 = time.time()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.5)
    model, cfg, _ = load_model(dev, swa=False)
    idx = load_cache('data/cache/tests_1111')[0]
    rows = idx.index.values if args.kind == 'all' else idx.index[idx.kind == args.kind].values
    rows = np.sort(rows)
    with Pool(args.workers, initializer=_init, initargs=(cfg, args.side)) as pool:
        for c0 in range(0, len(rows), args.chunk):
            part = os.path.join(args.out_dir, 'parts', f'part_{c0:06d}.npz')
            if os.path.exists(part):
                continue
            rr = rows[c0:c0 + args.chunk]
            B, G, A, T, GID = [], [], [], [], []
            for r, bins, globs, acts, turns in pool.imap(_work, rr, chunksize=4):
                assert bins is not None, f'第 {r} 列重播失敗'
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
            LP = np.zeros((len(sets), len(A)), np.float32)
            with torch.no_grad():
                for si, (_, _, m) in enumerate(sets):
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
            F = game_feats(LP, T, GID, rr)
            np.savez(part + '.tmp.npz', F=F.astype(np.float32), rows=rr, LPmean=LP.mean(1))
            os.replace(part + '.tmp.npz', part)
            print(f'{min(c0 + args.chunk, len(rows))}/{len(rows)} 盤（{time.time() - t0:.0f} 秒）', flush=True)
    parts = sorted(p for p in os.listdir(os.path.join(args.out_dir, 'parts')) if p.endswith('.npz') and 'tmp' not in p)
    Fs = [np.load(os.path.join(args.out_dir, 'parts', p)) for p in parts]
    F = np.concatenate([z['F'] for z in Fs])
    R = np.concatenate([z['rows'] for z in Fs])
    assert len(R) == len(rows) and np.array_equal(np.sort(R), rows)
    # 沒有某段手數的盤：用該欄的全體平均補（等於這段不提供資訊）
    colmean = np.nanmean(F, 0)
    F = np.where(np.isnan(F), colmean[None, :], F)
    names = [s[0] for s in sets[1:]]
    cols = [f'{n}@{lo}-{hi}' for lo, hi in PH for n in names]
    np.savez(os.path.join(args.out_dir, 'feat.npz'), F=F, rows=R, cols=np.array(cols), kinds=np.array([s[1] for s in sets[1:]] * len(PH)))
    print(f'完成：{len(R)} 盤 × {F.shape[1]} 維，{time.time() - t0:.0f} 秒')


if __name__ == '__main__':
    main()
