"""軌道 B 正式版：KataGo 主幹特徵「每盤平均向量＋PLDA」的新題分數，存成 src/head.py 的格式（S_<池>、q_<池>、c_<池>），
可以直接當 src/predict2.py --head_groups 的一組（例如「γ@runs/kgx_B_head_plda.npz」，和其他分類頭組一樣每題標準化後乘 γ）。
做法和自我測驗版 kgx_B_plda.py 相同（同一個 plda_component），差別只在資料盤：這裡是每位候選全部 10 盤，題目是本池的新題。
兩池完全分開（官方 Q10）；標準化、主成分、PLDA 的統計量只用本池候選盤，題目盤不參與。
用法: python -I -X utf8 experiments/kgx_B_prod.py --feat runs/kgx_B_gamefeat_raw.npz --mode all --pca 128 --alpha 0.1 --out runs/kgx_B_head_plda.npz
"""
import argparse
import json
import os
import sys

for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_v, '4')
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np

from cache import load_cache
from kgx_B_plda import game_vectors, plda_component


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default='runs/kgx_B_gamefeat_raw.npz')
    ap.add_argument('--mode', default='all', choices=['all', 'phase'])
    ap.add_argument('--pca', type=int, default=128)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--no_whiten', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    idx = load_cache('data/cache/tests_1111')[0]
    with np.load(args.feat) as f:
        assert (f['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), '特徵檔和快取順序對不上'
    X = game_vectors(args.feat, args.mode)
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    out = {'feat': args.feat, 'cfg': json.dumps(vars(args))}
    for pool in ['public', 'private']:  # 候選與題目的順序和 src/head.py 相同，predict2.py 會核對
        sub = idx[idx.pool == pool]
        cand = sub[sub.kind == 'cand']
        ckeys = list(dict.fromkeys(cand.key))
        cg = [cand.index[cand.key == c].to_numpy() for c in ckeys]
        qry = sub[sub.kind == 'query']
        qkeys = list(dict.fromkeys(qry.key))
        qg = [qry.index[qry.key == q].to_numpy() for q in qkeys]
        assert not set(np.concatenate(cg).tolist()) & set(np.concatenate(qg).tolist())
        S = plda_component(X, keys, col, cg, qg, args.pca, args.alpha, not args.no_whiten)
        assert S.shape == (len(qg), len(cg)) and np.isfinite(S).all()
        out[f'S_{pool}'] = S.astype(np.float32)
        out[f'q_{pool}'] = np.array(qkeys)
        out[f'c_{pool}'] = np.array(ckeys)
        print(f'{pool}：候選 {len(cg)} 位（{sum(len(g) for g in cg)} 盤）、題目 {len(qg)} 題（{sum(len(g) for g in qg)} 盤）完成', flush=True)
    np.savez(args.out, **out)
    print('已存到', args.out)


if __name__ == '__main__':
    main()
