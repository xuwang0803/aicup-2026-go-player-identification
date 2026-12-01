"""局部角度 (a) 第 3 版：同 nb2.py 的每手表示，但一次算出「題目每一手 × 600 位候選」的最近距離矩陣（分塊），再做幾種計分：
  raw    原始 NBNN：−平均_t min_u ||x_t − e_u||²（和 nb2.py 相同，用來核對）
  LN<K>  Local NBNN（McCann、Lowe 2012）：每一手只讓最近的 K 位候選加分，r_t＝第 K+1 近的距離，
         S[q, c] = Σ_t max(0, r_t − d_t(c)) ／ 題目手數（離得遠的候選不再被每一手的雜訊大幅扣分）
  vote   每一手投給最近的候選，S＝log((票數＋0.5)／(手數＋0.5·600))（＝LN1 的計數版）
--pair 1：每手表示改成「這一手＋同一盤下一手（自己的）」串接（2×dim 維），看連續兩手的局部習慣。
只存分數矩陣（鍵「名稱<變體>|1500|池|抽樣|k」），不存棋譜內容。
用法：python -I -X utf8 nb3.py --pool public --draws 0,1,2 --ks 1 --dim 32 --dirs 0,1,2,3,4,5,6,7 --name NT8 --out nb/NT8_public.npz
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np

from cache import load_cache
from nb2 import load_moves
from selftest_v6add import splits

LNK = [5, 20, 50]


def pairify(X, grow):
    """每手串接同一盤的下一手；每盤最後一手串接自己（不跨盤）。"""
    nxt = np.arange(1, len(X) + 1)
    last = np.r_[grow[1:] != grow[:-1], True]
    nxt[last] = np.flatnonzero(last)
    return np.ascontiguousarray(np.concatenate([X, X[nxt]], 1))


def scores_split(X, grow, cg, qg, qchunk=4096):
    ug, a, b = np.unique(grow, return_index=True, return_counts=True)
    lo = {int(g): (int(s), int(s + n)) for g, s, n in zip(ug, a, b)}

    def idx_of(gl):
        parts = [np.arange(*lo[int(g)]) for g in gl if int(g) in lo]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)
    qi = [idx_of(gl) for gl in qg]
    qn = np.array([len(v) for v in qi])
    assert (qn > 0).all()
    Q = X[np.concatenate(qi)]
    qq = (Q.astype(np.float64) ** 2).sum(1).astype(np.float32)
    qid = np.repeat(np.arange(len(qg)), qn)
    Qa = np.ascontiguousarray(np.concatenate([-2 * Q, np.ones((len(Q), 1), np.float32)], 1))
    Es = []
    for gl in cg:
        E = X[idx_of(gl)]
        Es.append(np.ascontiguousarray(np.concatenate([E, (E.astype(np.float64) ** 2).sum(1, keepdims=True).astype(np.float32)], 1).T))
    nc = len(cg)
    out = {v: np.zeros((len(qg), nc)) for v in ['raw', 'vote'] + [f'LN{K}' for K in LNK]}
    Mt = np.empty((nc, qchunk), np.float32)

    def addrows(A, ids, vals):
        st = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        A[ids[st]] += np.add.reduceat(vals, st, axis=0)
    for s in range(0, len(Q), qchunk):
        e = min(len(Q), s + qchunk)
        for c in range(nc):
            np.min(Qa[s:e] @ Es[c], axis=1, out=Mt[c, :e - s])
        m = np.ascontiguousarray(Mt[:, :e - s].T) + qq[s:e, None]
        np.maximum(m, 0, out=m)
        ids = qid[s:e]
        addrows(out['raw'], ids, -m.astype(np.float64))
        srt = np.partition(m, max(LNK), axis=1)[:, :max(LNK) + 1]
        srt.sort(1)
        V = np.zeros_like(m, dtype=np.float64)
        V[np.arange(len(m)), m.argmin(1)] = 1.0
        addrows(out['vote'], ids, V)
        for K in LNK:
            addrows(out[f'LN{K}'], ids, np.maximum(0.0, srt[:, K][:, None] - m).astype(np.float64))
    for v in out:
        if v == 'vote':
            out[v] = np.log((out[v] + 0.5) / (qn[:, None] + 0.5 * nc))
        else:
            out[v] /= qn[:, None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='public')
    ap.add_argument('--draws', default='0,1,2')
    ap.add_argument('--ks', default='1,2,3,5')
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--dirs', default='0')
    ap.add_argument('--kmin', type=int, default=7)
    ap.add_argument('--kmax', type=int, default=999)
    ap.add_argument('--pair', type=int, default=0)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    t0 = time.time()
    idx = load_cache('data/cache/tests_1111')[0]
    sp = splits(idx, 3)
    games = np.unique(np.concatenate([np.concatenate(v[0] + v[1]) for key, v in sp.items() if key[0] == args.pool]).astype(np.int64))
    X, grow = load_moves(games, [int(g) for g in args.dirs.split(',')], args.dim, args.kmin, args.kmax)
    if args.pair:
        X = pairify(X, grow)
    print(f'{args.pool}：{len(X):,} 手（{len(np.unique(grow))} 盤），方向 {args.dirs}，第 {args.kmin}～{args.kmax - 1} 手，{X.shape[1]} 維［{time.time() - t0:.0f} 秒］', flush=True)
    out = {}
    if os.path.exists(args.out):
        with np.load(args.out) as z:
            out = {k: z[k] for k in z.files}
    for d in [int(x) for x in args.draws.split(',')]:
        for k in [int(x) for x in args.ks.split(',')]:
            if f'{args.name}raw|1500|{args.pool}|{d}|{k}' in out:
                continue
            cg, qg = sp[args.pool, d, k]
            for v, S in scores_split(X, grow, cg, qg).items():
                out[f'{args.name}{v}|1500|{args.pool}|{d}|{k}'] = S.astype(np.float32)
            np.savez(args.out, **out)
            print(f'  {args.pool} 抽樣 {d} k={k} 完成［{time.time() - t0:.0f} 秒］', flush=True)
    print('已存到', args.out, flush=True)


if __name__ == '__main__':
    main()
