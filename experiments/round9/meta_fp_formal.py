"""第九輪：情境指紋的正式題分數檔（真正新題）。計分同 meta_fp_member.py（依執色扣平均、可逐欄標準化、組內白化、兩共變異數高斯）。
每池分開：統計量只用該池 600 位候選的全部 10 盤登錄盤估（不用題目盤、不跨池，官方 Q10）；題目＝該池 400 題、每題自己的 k 盤。
題目與候選順序同 runs/comp_real_v21.npz 的 questions_池、cands_池（ltr_real_dump.py 的 group_mats 會核對）。
輸出鍵：S_池（400×600 float32，列＝題目、欄＝候選，越高越像）、q_池、c_池。
用法：python -I -X utf8 experiments/round9/meta_fp_formal.py --feat 候選特徵.npz[,題目特徵.npz] --out 正式.npz --cols 0,...,8 --std 1
"""
import argparse
import sys

sys.path.insert(0, 'experiments')
sys.path.insert(0, 'experiments/round9')
sys.path.insert(0, 'src')
import numpy as np

import plda  # noqa: E402
from cache import load_cache  # noqa: E402
from meta_fp_member import fit_stats, transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)  # 逗號分隔的特徵檔（欄名要相同），合起來要涵蓋兩池全部候選與題目盤
    ap.add_argument('--out', required=True)
    ap.add_argument('--cols', default='')
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--std', type=int, default=1)
    args = ap.parse_args()
    Fs, Rs, cols0 = [], [], None
    for p in args.feat.split(','):
        f = np.load(p, allow_pickle=True)
        if cols0 is None:
            cols0 = f['cols']
        assert np.array_equal(f['cols'], cols0), f'{p} 的欄名和第一個檔不同'
        Fs.append(f['F'].astype(np.float64))
        Rs.append(f['rows'])
    F, frows = np.concatenate(Fs), np.concatenate(Rs)
    assert len(np.unique(frows)) == len(frows), '特徵檔之間有重複的盤'
    if args.cols:
        sel = [int(c) for c in args.cols.split(',')]
        F = F[:, sel]
        print('使用欄：' + '、'.join(str(cols0[c]) for c in sel))
    loc = {int(r): i for i, r in enumerate(frows)}
    idx = load_cache('data/cache/tests_1111')[0]
    comp = np.load('runs/comp_real_v21.npz')
    col_all, key_all = idx.color.to_numpy(dtype=str), idx.key.to_numpy(dtype=str)
    out = {}
    for pool in ['public', 'private']:
        q, c = list(comp[f'questions_{pool}']), list(comp[f'cands_{pool}'])
        sub = idx[idx.pool == pool]
        cand, qry = sub[sub.kind == 'cand'], sub[sub.kind == 'query']
        cg = [cand.index[cand.key == x].to_numpy() for x in c]
        qg = [qry.index[qry.key == x].to_numpy() for x in q]
        assert all(len(g) == 10 for g in cg) and all(len(g) in (1, 2, 3, 5) for g in qg)
        assert np.array_equal(np.array([len(g) for g in qg]), comp[f'k|{pool}']), '每題盤數和 comp_real_v21.npz 的 k 不同'  # Codex 第四輪
        er = np.concatenate(cg)
        assert not set(er.tolist()) & set(np.concatenate(qg).tolist())
        st = fit_stats(F[[loc[int(r)] for r in er]], key_all[er], col_all[er], args.alpha, bool(args.std))
        allr = np.concatenate([er] + qg)
        Y = transform(F[[loc[int(r)] for r in allr]], col_all[allr], st)
        pos = {int(r): i for i, r in enumerate(allr)}
        S = plda.scores(Y, [[pos[int(r)] for r in g] for g in cg], [[pos[int(r)] for r in g] for g in qg], st['lam'])
        assert S.shape == (len(q), len(c)) and np.isfinite(S).all()
        out[f'S_{pool}'] = S.astype(np.float32)
        out[f'q_{pool}'] = np.array(q)
        out[f'c_{pool}'] = np.array(c)
        kk = comp[f'k|{pool}']
        print(f'{pool}：{len(q)} 題 × {len(c)} 位候選；每題 k=1／2／3／5 的題數 ' + '／'.join(str(int((kk == k).sum())) for k in [1, 2, 3, 5]))
    np.savez(args.out, **out)
    print(f'存檔 {args.out}')


if __name__ == '__main__':
    main()
