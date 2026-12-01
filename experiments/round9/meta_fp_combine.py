"""第九輪：把同一盤「本人」與「對手」兩邊的情境指紋，按事先固定的比例平均成一份特徵檔（Codex 第四輪的第 2 優先）。
時間規則、日期、平台、是否計分是整盤共用的屬性，對手那一邊的著手也帶同一盤的情境證據；每盤仍只算一個觀測。
只合併兩邊都有的同名欄（例如 tc_byo0_10x3@0-10000），依快取列號 rows 對齊。輸出格式同 meta_fp_extract.py 的 feat.npz（F、rows、cols、kinds）。
用法：python -I -X utf8 experiments/round9/meta_fp_combine.py --self a.npz[,b.npz] --opp c.npz [--mode avg --w_self 0.5 | --mode concat] --out 合併.npz
"""
import argparse

import numpy as np


def load(paths):
    Fs, Rs, cols, kinds = [], [], None, None
    for p in paths.split(','):
        z = np.load(p, allow_pickle=True)
        if cols is None:
            cols, kinds = list(z['cols']), list(z['kinds'])
        assert list(z['cols']) == cols, f'{p} 的欄名不同'
        Fs.append(z['F'].astype(np.float64))
        Rs.append(z['rows'])
    R = np.concatenate(Rs)
    assert len(np.unique(R)) == len(R)
    return np.concatenate(Fs), R, cols, kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self', required=True)
    ap.add_argument('--opp', required=True)
    ap.add_argument('--w_self', type=float, default=0.5)
    ap.add_argument('--mode', default='avg', choices=['avg', 'concat'])  # concat：本人欄＋對手欄接在一起（對手欄名加 opp: 前綴），讓 PLDA 自己學兩邊的共變異
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    Fs, Rs, cs, ks = load(args.self)
    Fo, Ro, co, _ = load(args.opp)
    common = [c for c in cs if c in co]
    assert common, '兩邊沒有同名欄'
    order_o = {int(r): i for i, r in enumerate(Ro)}
    assert all(int(r) in order_o for r in Rs), '對手側缺某些盤'
    io = np.array([order_o[int(r)] for r in Rs])
    A = Fs[:, [cs.index(c) for c in common]]
    B = Fo[io][:, [co.index(c) for c in common]]
    if args.mode == 'concat':
        F = np.concatenate([A, B], 1)
        out_cols = common + ['opp:' + c for c in common]
        out_kinds = [ks[cs.index(c)] for c in common] * 2
    else:
        F = args.w_self * A + (1 - args.w_self) * B
        out_cols, out_kinds = common, [ks[cs.index(c)] for c in common]
    r = [np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(len(common))]
    print(f'{len(Rs)} 盤、{len(common)} 欄；{"串接" if args.mode == "concat" else f"平均，本人權重 {args.w_self:g}"}。同盤本人與對手的相關：' + '、'.join(f'{c.split("@")[0]} {v:.3f}' for c, v in zip(common, r)))
    np.savez(args.out, F=F.astype(np.float32), rows=Rs, cols=np.array(out_cols), kinds=np.array(out_kinds))
    print(f'存檔 {args.out}')


if __name__ == '__main__':
    main()
