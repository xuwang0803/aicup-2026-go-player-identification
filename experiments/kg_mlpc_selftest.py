"""任一份每池標準化後的 runs/win 窗口檔，用 experiments/kgx_A_heads.py 的 train_head（預設＝第十五版的 mlpc256：hid 512、扣共同成分、每段 256 窗口、3000 步）
跑候選池自我測驗，存成 selftest_v9add.py 讀得懂的 npz（鍵「名稱|1500|池|抽樣|k」，float16）。做法和 kgx_A_heads.py 的 main 相同：
每池只把候選盤第 7 手以後的窗口放上顯示卡，每個（池, 抽樣, k）只用資料盤訓練，題目盤只拿來打分。
用法: python -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_b5_z.npz --name kgL5 --out runs/heads_kgL5.npz [--seed 0] [--mem 0.35]
"""
import argparse
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch

from cache import load_cache
from kgx_A_heads import load_emb, train_head
from selftest_open import qscore
from selftest_v6add import splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hid', type=int, default=512)
    ap.add_argument('--M', type=int, default=256)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--mem', type=float, default=0.35)
    ap.add_argument('--only', default='')  # 只跑某一組（例如 public|0|1），核對程式用；這時不存檔
    ap.add_argument('--k_from', type=int, default=7)
    ap.add_argument('--k_to', type=int, default=0)  # 只用到第幾手之前的窗口（0＝到終局；開局專練模型用 40）
    args = ap.parse_args()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    idx = load_cache('data/cache/tests_1111')[0]
    with np.load(args.win, allow_pickle=True) as w:
        assert (w['key'].astype(str) == idx.key.to_numpy(dtype=str)).all()
        row, kk = w['row'], w['k'].astype(np.int64)
    assert (np.diff(row) >= 0).all()
    mm = load_emb(args.win)
    sp = splits(idx, 3)
    r_all = np.arange(len(idx))
    out, t0 = {}, time.time()
    for p in ['public', 'private']:
        crow = idx.index[(idx.pool == p) & (idx.kind == 'cand')].to_numpy()
        assert (np.diff(crow) == 1).all()
        a, b = np.searchsorted(row, crow[0]), np.searchsorted(row, crow[-1], side='right')
        keep = a + np.flatnonzero((kk[a:b] >= args.k_from) & ((kk[a:b] < args.k_to) if args.k_to else True))
        emb = torch.from_numpy(np.asarray(mm[keep])).to(dev)
        rowp = row[keep]
        start, end = np.searchsorted(rowp, r_all), np.searchsorted(rowp, r_all, side='right')
        for (pp, d, k), (cg, qg) in sp.items():
            if pp != p or (args.only and f'{p}|{d}|{k}' != args.only):
                continue
            assert all(len(g) == 10 - k for g in cg) and all(len(g) == k for g in qg)
            S = train_head(emb, start, end, cg, qg, steps=args.steps, seed=args.seed, hid=args.hid, M=args.M, center=True)
            out[p, d, k] = S
            print(f'  {args.name} {p}|{d}|{k}：單獨 {qscore(S.astype(np.float64)).mean():.4f}（{(time.time() - t0) / 60:.1f} 分）', flush=True)
        del emb
        torch.cuda.empty_cache()
    if args.only:
        return
    allv = np.mean([qscore(S.astype(np.float64)).mean() for S in out.values()])
    print(f'{args.name} 單獨（24 個平均）{allv:.4f}；public {np.mean([qscore(S.astype(np.float64)).mean() for (p, d, k), S in out.items() if p == "public"]):.4f}、'
          f'private {np.mean([qscore(S.astype(np.float64)).mean() for (p, d, k), S in out.items() if p == "private"]):.4f}', flush=True)
    np.savez(args.out, **{f'{args.name}|1500|{p}|{d}|{k}': S.astype(np.float16) for (p, d, k), S in out.items()})
    print('已存', args.out, flush=True)


if __name__ == '__main__':
    main()
