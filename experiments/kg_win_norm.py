"""把 KataGo 主幹特徵（runs/win/kg_r1d.npz）每池分開標準化，給 cosine 分類頭用。
原始特徵有很大的共同成分，cosine 之下幾乎每手都指向同一個方向（11/13 第 2 關分類頭單獨只有 0.028）。
統計量只用該池候選盤、第 7 手以後的窗口（Q10：候選池可以用來正規化，兩池不混用）；套用到該池的候選盤與題目盤。
輸出兩種（格式同 runs/win）：
  _z：每維扣平均、除標準差
  _w128：再做主成分白化，取前 128 維
用法: python -I -X utf8 experiments/kg_win_norm.py runs/win/kg_r1d.npz
"""
import sys

sys.path.insert(0, 'src')
import numpy as np

from cache import load_cache

src = sys.argv[1]
d = np.load(src, allow_pickle=True)
idx = load_cache('data/cache/tests_1111')[0]
assert (d['key'].astype(str) == idx.key.to_numpy(dtype=str)).all()
row, k = d['row'], d['k'].astype(np.int64)
emb = d['emb']
pool_of = idx.pool.values[row]
cand_of = (idx.kind.values[row] == 'cand') & (k >= 7)
Z = np.empty(emb.shape, np.float16)
W = np.empty((len(emb), min(128, emb.shape[1])), np.float16)  # 輸入不到 128 維（例如策略頭 48 維）時取全部
for p in ['public', 'private']:
    sel = np.flatnonzero(pool_of == p)
    fit = np.flatnonzero((pool_of == p) & cand_of)
    x = emb[fit].astype(np.float32)
    mu, sd = x.mean(0), x.std(0) + 1e-4
    xz = (x - mu) / sd
    cov = xz.T @ xz / len(xz)
    ev, V = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1][:128]
    P = V[:, order] / np.sqrt(ev[order] + 1e-6)
    for s in range(0, len(sel), 200000):
        part = sel[s:s + 200000]
        zz = (emb[part].astype(np.float32) - mu) / sd
        Z[part] = zz.astype(np.float16)
        W[part] = (zz @ P).astype(np.float16)
    print(f'{p}：統計量用 {len(fit):,} 個候選窗口，套用到 {len(sel):,} 個窗口；前 128 個主成分解釋 {ev[order].sum() / ev.sum():.1%} 的變異', flush=True)
common = {kk: d[kk] for kk in ['row', 'k', 'key', 'ckpt', 'lp', 'ent', 'pmax'] if kk in d.files}  # 中間層的檔沒有 lp／ent／pmax
base = src[:-4]
np.savez(base + '_z.npz', emb=Z, **common)
np.savez(base + '_w128.npz', emb=W, **common)
print('已存', base + '_z.npz', base + '_w128.npz')
