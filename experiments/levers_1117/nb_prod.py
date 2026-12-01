"""合併版的 NBNN 正式頭檔：每池新題 × 本池 600 位候選的 Local NBNN 分數，存成 src/head.py 的格式（S_<池>、q_<池>、c_<池>、feat、cfg）。
每手表示和自我測驗版相同（nb3.py --dirs 0,1,2,3,4,5,6,7 --dim 32 --kmin 7）：trunkfinal 選擇殘差的 8 方向平均，投影到訓練集擬合的
ubm_trunkfinal.npz 前 32 維。計分直接呼叫 nb3.scores_split（和自我測驗同一個函式），取 LN5、LN20 兩個變體。
候選與題目的順序和 kgx_B_prod_tr.py 相同，variant_real.py 會再核對一次。
兩池完全分開（官方 Q10）：題目只和本池候選比，投影不用測試資料。
--check 1：先用同一套流程重算自我測驗 public 抽樣 0、k=1，和研究時存的 NT8_public.npz 比對。
nb2.py、nb3.py、npzmap.py、ubm_trunkfinal.npz 是從研究資料夾（runs/levers_night_1117/local）原樣複製來的。
用法：python -I -X utf8 experiments/levers_1117/nb_prod.py --out_dir runs/head --check 1
"""
import argparse
import json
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
from nb3 import scores_split
from selftest_v6add import splits

DIRS, DIM, KMIN, KMAX = list(range(8)), 32, 7, 999
VAR = {'NBLN5T8': 'LN5', 'NBLN20T8': 'LN20'}
NT8 = 'runs/levers_night_1117/local/nb/NT8_public.npz'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='runs/head')
    ap.add_argument('--check', type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    idx = load_cache('data/cache/tests_1111')[0]
    if args.check:
        sp = splits(idx, 3)
        games = np.unique(np.concatenate([np.concatenate(v[0] + v[1]) for key, v in sp.items() if key[0] == 'public']).astype(np.int64))
        X, grow = load_moves(games, DIRS, DIM, KMIN, KMAX)
        out = scores_split(X, grow, *sp['public', 0, 1])
        with np.load(NT8) as z:
            for v in VAR.values():
                d = float(np.abs(out[v].astype(np.float32) - z[f'NT8{v}|1500|public|0|1']).max())
                print(f'核對：自我測驗 public 抽樣 0、k=1 的 {v} 和 NT8_public.npz 最大差 {d:.2e}［{time.time() - t0:.0f} 秒］', flush=True)
                assert d < 1e-4, f'{v} 和研究時的分數不同'
        del X, grow, out
    res = {nm: {'feat': f'nbnn:kg_r1d_res_trunkfinal 8dir dim{DIM} kmin{KMIN} {v}',
                'cfg': json.dumps({'dirs': DIRS, 'dim': DIM, 'kmin': KMIN, 'kmax': KMAX, 'variant': v})} for nm, v in VAR.items()}
    for pool in ['public', 'private']:
        sub = idx[idx.pool == pool]
        cand = sub[sub.kind == 'cand']
        ckeys = list(dict.fromkeys(cand.key))
        cg = [cand.index[cand.key == c].to_numpy() for c in ckeys]
        qry = sub[sub.kind == 'query']
        qkeys = list(dict.fromkeys(qry.key))
        qg = [qry.index[qry.key == q].to_numpy() for q in qkeys]
        assert not set(np.concatenate(cg).tolist()) & set(np.concatenate(qg).tolist())
        games = np.unique(np.concatenate(cg + qg)).astype(np.int64)
        X, grow = load_moves(games, DIRS, DIM, KMIN, KMAX)
        print(f'{pool}：候選 {len(cg)} 位（{sum(len(g) for g in cg)} 盤）、題目 {len(qg)} 題（{sum(len(g) for g in qg)} 盤）；'
              f'{len(X):,} 手，有手的盤 {len(np.unique(grow))}／{len(games)}［{time.time() - t0:.0f} 秒］', flush=True)
        out = scores_split(X, grow, cg, qg)
        for nm, v in VAR.items():
            S = out[v]
            assert S.shape == (len(qg), len(cg)) and np.isfinite(S).all()
            res[nm][f'S_{pool}'] = S.astype(np.float32)
            res[nm][f'q_{pool}'] = np.array(qkeys)
            res[nm][f'c_{pool}'] = np.array(ckeys)
        print(f'{pool} 完成［{time.time() - t0:.0f} 秒］', flush=True)
        del X, grow, out
    for nm in VAR:
        np.savez(os.path.join(args.out_dir, nm + '.npz'), **res[nm])
        print('已存到', os.path.join(args.out_dir, nm + '.npz'), flush=True)


if __name__ == '__main__':
    main()
