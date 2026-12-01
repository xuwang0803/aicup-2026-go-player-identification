"""局部角度 (a) 第 2 版：NBNN（Boiman、Shechtman、Irani 2008）式「題目每一手到候選最近的一手」比對，快速版，可以算全部自我測驗切分。
每手：trunkfinal 選擇殘差 → 訓練集擬合的每維標準化＋主成分前 --dim 維、除以 sqrt(特徵值)（ubm_trunkfinal.npz，和 nbnn.py 相同）。
--dirs 0 只用原方向；--dirs 0,1,...,7 用 8 個方向投影後的平均（投影是線性的，等於先平均殘差再投影；會核對各方向的手序相同）。
--kmin／--kmax：只用目標玩家第 kmin～kmax−1 手（預設 7～999，和 PB 相同）。
分數：S[q, c] = −(1/題目手數) Σ_t min_u ||x_t − e_u||²（e_u：候選 c 資料盤的手）。
--stat cnt：另存每一手「最近的一手落在哪位候選」的次數（Local NBNN 的簡化：只數第一近鄰，S＝log((次數+0.5)/(題目手數+0.5·600))）。
只存分數矩陣（鍵「名稱|1500|池|抽樣|k」，和其他 head 檔同格式），不存棋譜內容。
用法：python -I -X utf8 nb2.py --pool public --draws 0,1,2 --ks 1 --dim 32 --name NB32 --out nb/NB32_public_k1.npz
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
from npzmap import mmap
from selftest_v6add import splits

R = 'runs/'


def dir_file(g):
    return R + 'win/kg_r1d_res_trunkfinal.npz' if g == 0 else R + f'tta_full/kg_r1d_res_s{g}_trunkfinal.npz'


def load_moves(games, dirs, dim, kmin, kmax):
    ubm = np.load(HERE + '/ubm_trunkfinal.npz')
    Vw = ubm['V'][:, :dim] / np.sqrt(ubm['ev'][:dim])[None, :]
    W = (Vw / ubm['sd'][:, None]).astype(np.float32)
    off = ((ubm['mu'] / ubm['sd']) @ Vw).astype(np.float32)
    X = row0 = k0 = sel = None
    for g in dirs:
        f = dir_file(g)
        row = np.asarray(mmap(f, 'row')).astype(np.int64)
        k = np.asarray(mmap(f, 'k')).astype(np.int64)
        if X is None:
            assert (np.diff(row) >= 0).all()
            sel = np.flatnonzero(np.isin(row, games) & (k >= kmin) & (k < kmax))
            row0, k0 = row, k
            X = np.zeros((len(sel), dim), np.float64)
        else:
            assert (row == row0).all() and (k == k0).all(), f'{f} 的手序和原方向不同'
        emb = mmap(f, 'emb')
        for s in range(0, len(sel), 65536):
            ss = sel[s:s + 65536]
            x = np.asarray(emb[ss[0]:ss[-1] + 1], dtype=np.float32)[ss - ss[0]]
            assert np.isfinite(x).all()
            X[s:s + len(ss)] += x @ W - off
    X /= len(dirs)
    return X.astype(np.float32), row0[sel]


def nbnn_split(X, grow, cg, qg, qchunk=8192, cnt=False):
    lo = {}
    ug, a, b = np.unique(grow, return_index=True, return_counts=True)
    for g, s, n in zip(ug, a, b):
        lo[int(g)] = (int(s), int(s + n))

    def idx_of(gl):
        parts = [np.arange(*lo[int(g)]) for g in gl if int(g) in lo]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)
    qi = [idx_of(gl) for gl in qg]
    qn = np.array([len(v) for v in qi])
    assert (qn > 0).all(), '有題目沒有任何手'
    Q = X[np.concatenate(qi)]
    qq = (Q.astype(np.float64) ** 2).sum(1)
    qoff = np.r_[0, np.cumsum(qn)[:-1]]
    Qa = np.ascontiguousarray(np.concatenate([-2 * Q, np.ones((len(Q), 1), np.float32)], 1))
    S = np.zeros((len(qg), len(cg)))
    best = np.full(len(Q), np.inf, np.float32) if cnt else None
    who = np.zeros(len(Q), np.int64) if cnt else None
    m = np.empty(len(Q), np.float32)
    for c, gl in enumerate(cg):
        E = X[idx_of(gl)]
        Ea = np.ascontiguousarray(np.concatenate([E, (E.astype(np.float64) ** 2).sum(1, keepdims=True).astype(np.float32)], 1).T)
        for s in range(0, len(Q), qchunk):
            np.min(Qa[s:s + qchunk] @ Ea, axis=1, out=m[s:s + qchunk])
        S[:, c] = -np.add.reduceat(m.astype(np.float64) + qq, qoff) / qn
        if cnt:
            better = m < best
            best[better] = m[better]
            who[better] = c
    C = None
    if cnt:
        C = np.zeros((len(qg), len(cg)))
        qid = np.repeat(np.arange(len(qg)), qn)
        np.add.at(C, (qid, who), 1.0)
        C = np.log((C + 0.5) / (qn[:, None] + 0.5 * len(cg)))
    return S, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='public')
    ap.add_argument('--draws', default='0,1,2')
    ap.add_argument('--ks', default='1,2,3,5')
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--dirs', default='0')
    ap.add_argument('--kmin', type=int, default=7)
    ap.add_argument('--kmax', type=int, default=999)
    ap.add_argument('--stat', default='')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    t0 = time.time()
    idx = load_cache('data/cache/tests_1111')[0]
    sp = splits(idx, 3)
    draws = [int(x) for x in args.draws.split(',')]
    ks = [int(x) for x in args.ks.split(',')]
    games = np.unique(np.concatenate([np.concatenate(v[0] + v[1]) for key, v in sp.items() if key[0] == args.pool]).astype(np.int64))
    X, grow = load_moves(games, [int(g) for g in args.dirs.split(',')], args.dim, args.kmin, args.kmax)
    print(f'{args.pool}：{len(X):,} 手（{len(np.unique(grow))} 盤），方向 {args.dirs}，第 {args.kmin}～{args.kmax - 1} 手，{args.dim} 維［{time.time() - t0:.0f} 秒］', flush=True)
    out = {}
    if os.path.exists(args.out):
        with np.load(args.out) as z:
            out = {k: z[k] for k in z.files}
    for d in draws:
        for k in ks:
            key = f'{args.name}|1500|{args.pool}|{d}|{k}'
            if key in out:
                continue
            cg, qg = sp[args.pool, d, k]
            S, C = nbnn_split(X, grow, cg, qg, cnt=args.stat == 'cnt')
            out[key] = S.astype(np.float32)
            if C is not None:
                out[f'{args.name}C|1500|{args.pool}|{d}|{k}'] = C.astype(np.float32)
            np.savez(args.out, **out)
            print(f'  {args.pool} 抽樣 {d} k={k} 完成［{time.time() - t0:.0f} 秒］', flush=True)
    print('已存到', args.out, flush=True)


if __name__ == '__main__':
    main()
