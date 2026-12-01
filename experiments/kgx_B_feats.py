"""軌道 B：KataGo 主幹特徵（runs/win/kg_r1d*.npz，每個窗口是目標玩家的一手）每盤、每個手數段的窗口加總與手數，給 kgx_B_plda.py 算每盤平均向量。
手數段：第 7～39 手、第 40～99 手、第 100 手以後（k 是整盤的手數，從 0 起算；「第 7 手以後」和 kg_win_norm.py、KG 分類頭相同）。
npz 裡的陣列都沒有壓縮，emb 用 zipfile 分段讀，不必整個載入記憶體。這一步只做加總，不估任何統計量（標準化、主成分、PLDA 都在 kgx_B_plda.py 只用資料盤估）。
輸出：sums（盤數 × 3 × 維度，float64）、cnt（盤數 × 3）、key、src。
用法: python -I -X utf8 experiments/kgx_B_feats.py runs/win/kg_r1d.npz runs/kgx_B_gamefeat_raw.npz
"""
import sys
import time
import zipfile

import numpy as np
from numpy.lib import format as fmt

EDGES = [7, 40, 100]
CHUNK = 32768


def open_member(z, name):
    fh = z.open(name + '.npy')
    ver = fmt.read_magic(fh)
    shape, fortran, dtype = fmt.read_array_header_1_0(fh) if ver == (1, 0) else fmt.read_array_header_2_0(fh)
    assert not fortran
    return fh, shape, dtype


def main(src, out):
    t0 = time.time()
    with np.load(src, allow_pickle=False) as d:
        row, k, key = d['row'].astype(np.int64), d['k'].astype(np.int64), d['key']
    assert (np.diff(row) >= 0).all()
    n = len(key)
    ph = np.searchsorted(EDGES, k, side='right') - 1  # -1：第 7 手以前（不用）；0／1／2：三個手數段
    g = row * 3 + np.maximum(ph, 0)
    use = ph >= 0
    assert (np.diff(g[use]) >= 0).all(), '同一盤的窗口手數不是由小到大'
    with zipfile.ZipFile(src) as z:
        fh, shape, dtype = open_member(z, 'emb')
        assert shape[0] == len(row) and dtype == np.float16
        D = shape[1]
        sums = np.zeros((n * 3, D))
        for s in range(0, len(row), CHUNK):
            m = min(CHUNK, len(row) - s)
            x = np.frombuffer(fh.read(m * D * 2), np.float16).reshape(m, D)
            u = use[s:s + m]
            if not u.any():
                continue
            gg, xx = g[s:s + m][u], x[u].astype(np.float64)
            assert np.isfinite(xx).all()
            cut = np.flatnonzero(np.r_[True, gg[1:] != gg[:-1]])
            sums[gg[cut]] += np.add.reduceat(xx, cut, axis=0)
        assert not fh.read(1)
    cnt = np.bincount(g[use], minlength=n * 3).reshape(n, 3)
    np.savez(out, sums=sums.reshape(n, 3, D), cnt=cnt, key=key, src=src)
    tot = cnt.sum(1)
    print(f'{src}：{n:,} 盤、{len(row):,} 個窗口（第 7 手以後 {int(use.sum()):,} 個）、{D} 維；'
          f'第 7 手以後沒有窗口的盤 {int((tot == 0).sum())}，各段沒有窗口的盤 {[int((cnt[:, j] == 0).sum()) for j in range(3)]}；'
          f'耗時 {time.time() - t0:.0f} 秒；已存到 {out}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
