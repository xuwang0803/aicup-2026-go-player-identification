"""局部角度第 1 步：在訓練集（非測試資料）每手選擇殘差的抽樣上，擬合每維標準化、主成分與 k-means（當作「手的類型」字典，類似語者辨識的 UBM）。
資料：runs/kgtrain_p3000g8s1_res、kgtrain_p4000g8s1_res 的 emb.npy（手數 × 1152 float16，層序 b5／b11／trunkfinal），只取 trunkfinal（第 768～1151 欄）。
每個資料夾取 NCH 段、每段 CH 手（等距、連續讀，避免亂跳），合計約 24 萬手。只存統計量（平均、標準差、主成分、中心）。
輸出：ubm_trunkfinal.npz（mu、sd、ev、V（384×384，欄是主成分，由大到小）、C<K>（K×D 中心，D＝PCA 維度））。
"""
import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
R = 'runs/'
DIRS = [R + 'kgtrain_p3000g8s1_res', R + 'kgtrain_p4000g8s1_res']
NCH, CH = 30, 4000
D = 64
KS = [8, 16, 32, 64]


def sample(d):
    with np.load(d + '/meta.npz', allow_pickle=False) as m:
        n = int(m['n'])
        layers = list(m['layers'].astype(str))
    assert layers == ['trunk_after_block5', 'trunk_after_block11', 'trunkfinal']
    emb = np.load(d + '/emb.npy', mmap_mode='r')
    starts = np.linspace(0, n - CH, NCH).astype(np.int64)
    return np.concatenate([np.asarray(emb[s:s + CH, 768:1152], dtype=np.float32) for s in starts])


def kmeans(X, K, it=30, seed=0):
    rng = np.random.default_rng(seed)
    # k-means++ 起始（在 2 萬手子樣本上挑，省時間）
    sub = X[rng.choice(len(X), min(20000, len(X)), replace=False)]
    C = [sub[rng.integers(len(sub))]]
    d2 = ((sub - C[0]) ** 2).sum(1)
    for _ in range(1, K):
        C.append(sub[rng.choice(len(sub), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((sub - C[-1]) ** 2).sum(1))
    C = np.stack(C)
    xx = (X ** 2).sum(1)
    for t in range(it):
        dist = xx[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        a = dist.argmin(1)
        cnt = np.bincount(a, minlength=K)
        newC = np.zeros_like(C)
        np.add.at(newC, a, X)
        empty = cnt == 0
        newC[~empty] /= cnt[~empty, None]
        newC[empty] = X[rng.choice(len(X), int(empty.sum()), replace=False)]
        shift = np.abs(newC - C).max()
        C = newC
        if shift < 1e-4:
            break
    inertia = float(dist[np.arange(len(X)), a].mean())
    return C, cnt, inertia


def main():
    t0 = time.time()
    X = np.concatenate([sample(d) for d in DIRS])
    assert np.isfinite(X).all()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    ev, V = np.linalg.eigh(Z.T @ Z / len(Z))
    o = np.argsort(ev)[::-1]
    ev, V = ev[o], V[:, o]
    print(f'抽樣 {len(X):,} 手；主成分解釋比例：前 16／32／64／128 維 {ev[:16].sum() / ev.sum():.3f}／{ev[:32].sum() / ev.sum():.3f}／'
          f'{ev[:64].sum() / ev.sum():.3f}／{ev[:128].sum() / ev.sum():.3f}［{time.time() - t0:.0f} 秒］', flush=True)
    P = (Z @ V[:, :D]).astype(np.float32)
    out = dict(mu=mu, sd=sd, ev=ev, V=V, D=D)
    for K in KS:
        C, cnt, inertia = kmeans(P, K)
        out[f'C{K}'] = C
        print(f'K={K}：平均平方距離 {inertia:.2f}（總變異 {float((P ** 2).sum(1).mean()):.2f}）；每群手數比例最小 {cnt.min() / len(P):.4f}、最大 {cnt.max() / len(P):.4f}［{time.time() - t0:.0f} 秒］', flush=True)
    np.savez(OUT + '/ubm_trunkfinal.npz', **out)
    print('已存到', OUT + '/ubm_trunkfinal.npz', flush=True)


if __name__ == '__main__':
    main()
