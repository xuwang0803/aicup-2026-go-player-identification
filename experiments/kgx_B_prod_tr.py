"""訓練集混入 PLDA（kgx_B_plda_tr.py）的正式版：新題分數存成 src/head.py 的格式（S_<池>、q_<池>、c_<池>），當 src/predict2.py --head_groups 的一個成員。
計算和自我測驗版共用 kgx_B_plda_tr.component，差別只在資料盤：每位候選全部 10 盤、題目是本池的新題。
兩池完全分開（官方 Q10）：每維標準化與顏色平均只用本池候選盤；訓練集玩家（同一份，非測試資料）兩池都用；題目盤不參與任何統計量。
w＝0 時和 kgx_B_prod.py --mode all --pca 0 相同。
用法: python -I -X utf8 experiments/kgx_B_prod_tr.py --feat runs/kgx_B_gamefeat_res_trunkfinal.npz --layer trunkfinal --train runs/kgx_B_trainfeat_r1d_res.npz --alpha 0.3 --w 10 --out runs/head/kgTPFw10.npz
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
from kgx_B_plda_tr import component, load_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--layer', required=True)
    ap.add_argument('--train', default='runs/kgx_B_trainfeat_r1d_res.npz')
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--w', type=float, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    idx = load_cache('data/cache/tests_1111')[0]
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    X, Xt, pidt, colt = load_inputs(args.feat, args.train, args.layer, keys)
    out = {'feat': args.feat, 'cfg': json.dumps(vars(args))}
    for pool in ['public', 'private']:  # 候選與題目的順序和 src/head.py、kgx_B_prod.py 相同，predict2.py 會核對
        sub = idx[idx.pool == pool]
        cand = sub[sub.kind == 'cand']
        ckeys = list(dict.fromkeys(cand.key))
        cg = [cand.index[cand.key == c].to_numpy() for c in ckeys]
        qry = sub[sub.kind == 'query']
        qkeys = list(dict.fromkeys(qry.key))
        qg = [qry.index[qry.key == q].to_numpy() for q in qkeys]
        assert not set(np.concatenate(cg).tolist()) & set(np.concatenate(qg).tolist())
        S = component(X, keys, col, cg, qg, Xt, pidt, colt, args.alpha, [args.w])[args.w]
        assert S.shape == (len(qg), len(cg)) and np.isfinite(S).all()
        out[f'S_{pool}'] = S.astype(np.float32)
        out[f'q_{pool}'] = np.array(qkeys)
        out[f'c_{pool}'] = np.array(ckeys)
        print(f'{pool}：候選 {len(cg)} 位（{sum(len(g) for g in cg)} 盤）、題目 {len(qg)} 題（{sum(len(g) for g in qg)} 盤）完成', flush=True)
    np.savez(args.out, **out)
    print('已存到', args.out)


if __name__ == '__main__':
    main()
