"""在真實題目上快速組出「只改分類頭分組、組權重、--open_g、--kg_g」的變化版，並寫成提交檔。
和 src/predict2.py 的合併完全相同：S = rz(B + Σ γ·rz(組內各成員 rz 後的平均) + o·O) + z·Z，B、O、Z 取自第二十一版的
runs/comp_real_v21.npz（這三項不受分組與權重影響），各成員分數取自 runs/head/{名稱}.npz。新題不校正，直接取前五名。
第二十一版設定要逐位元重現 comp_real_v21 的 S 與 submissions/sub_1114_v21.csv。原題 800 列照抄第二十一版。
用法: python -I -X utf8 experiments/variant_real.py --name v22a --groups "12:E17,E17b,sgE17M8,sgE17M8b;5:sg,...;..." --o 8 --z 0.625 [--out submissions/sub_1115_v22a.csv]
--groups 用 runs/head/ 底下的檔名（不含 .npz）；--check 只核對第二十一版。
"""
import argparse
import sys

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments/excl')
import numpy as np
import pandas as pd
from excl_lib import rerank, rerank_bp, rerank_groups

R = 'runs/'
V21 = ('12:E17,E17b,sgE17M8,sgE17M8b;5:sg,sg12,sg11,sg13,sg14,sg15,sgM8;1.5:sgM8,sgM4;'
       '8:kgZ_mlpc256,kgZ_mlpc256_s1,kgRF,kgR5,kgR11;'
       '40:kgTPFw3,kgTP5w3,kgTP11w3,kgTPFa3w1,kgTP5a3w1,kgTP11a3w1,kgTP8w3,kgTP14w3,kgTP8a3w1,kgTP14a3w1,kgTK5w3,kgTK11w3,kgTKFw3,kgTK5a3w1,kgTK11a3w1,kgTKFa3w1;'
       '12:kgAdP')


def rz(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def scores(groups, o, z, comp, cache):
    out = {}
    for pool in ['public', 'private']:
        q, c = list(comp[f'questions_{pool}']), list(comp[f'cands_{pool}'])
        S = comp[f'B|{pool}'].astype(np.float64).copy()
        for part in filter(None, groups.split(';')):
            gm, names = part.split(':', 1)
            zt = []
            for nm in names.split(','):
                if nm not in cache:
                    cache[nm] = np.load(R + f'head/{nm}.npz', allow_pickle=False)
                h = cache[nm]
                assert list(h[f'q_{pool}']) == q and list(h[f'c_{pool}']) == c, f'{nm} 的題目或候選順序對不上'
                zt.append(rz(h[f'S_{pool}'].astype(np.float64)))
            S = S + float(gm) * rz(sum(zt) / len(zt))
        S = S + o * comp[f'O|{pool}']
        S = rz(S) + z * comp[f'Z|{pool}']
        out[pool] = S
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='v21')
    ap.add_argument('--groups', default=V21)
    ap.add_argument('--o', type=float, default=8.0)
    ap.add_argument('--z', type=float, default=0.625)
    ap.add_argument('--out', default='')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--excl', default='', help='跨題互斥重排「溫度倍數,λ,交替正規化次數」，例如 0.5,0.5,500；空白＝不重排')
    ap.add_argument('--tk', default='0.266,0.191,0.167,0.167', help='每題 1／2／3／5 盤的溫度 T_k')
    ap.add_argument('--excl_groups', default='', help='分群互斥：各群的盤數，例如 2,3,5|1,3（每群用同一個 λ）；空白＝400 題全域')
    ap.add_argument('--bp', default='', help='分群互斥改用 Bethe 信念傳播「溫度倍數,λ,次數」，例如 0.7,0.5,60（阻尼 0.5、容許 1e-3）；要配 --excl_groups，不和 --excl 同用')
    args = ap.parse_args()
    comp = np.load(R + 'comp_real_v21.npz', allow_pickle=False)
    cache = {}
    base = scores(V21, 8.0, 0.625, comp, cache)
    for pool in base:
        d = np.abs(base[pool] - comp[f'S|{pool}']).max()
        assert d < 1e-9, f'第二十一版重現失敗：{pool} 最大差 {d}'
    sub21 = pd.read_csv('submissions/sub_1114_v21.csv')
    S = scores(args.groups, args.o, args.z, comp, cache)
    if args.excl:
        ts, lam, n_iter = args.excl.split(',')
        ts, lam, n_iter = float(ts), float(lam), int(n_iter)
        tk = dict(zip([1, 2, 3, 5], map(float, args.tk.split(','))))
        for pool in S:
            if args.excl_groups:
                groups = [[int(x) for x in g.split(',')] for g in args.excl_groups.split('|')]
                S[pool] = rerank_groups(S[pool], comp[f'k|{pool}'], tk, ts, groups, [lam] * len(groups), n_iter)
            else:
                S[pool] = rerank(S[pool], comp[f'k|{pool}'], tk, ts, lam, n_iter)
            print(f'{pool} 互斥重排：溫度倍數 {ts}、λ {lam}、交替正規化 {n_iter} 次、T_k {args.tk}、分群 {args.excl_groups or "全域"}', flush=True)
    if args.bp:
        assert args.excl_groups and not args.excl, '--bp 要配 --excl_groups，不和 --excl 同用'
        ts, lam, n_iter = args.bp.split(',')
        ts, lam, n_iter = float(ts), float(lam), int(n_iter)
        tk = dict(zip([1, 2, 3, 5], map(float, args.tk.split(','))))
        groups = [[int(x) for x in g.split(',')] for g in args.excl_groups.split('|')]
        for pool in S:
            S[pool] = rerank_bp(S[pool], comp[f'k|{pool}'], tk, ts, groups, [lam] * len(groups), n_iter)
            print(f'{pool} 信念傳播重排：溫度倍數 {ts}、λ {lam}、{n_iter} 次、T_k {args.tk}、分群 {args.excl_groups}', flush=True)
    rows = []
    for pool in ['public', 'private']:
        q, c = comp[f'questions_{pool}'], comp[f'cands_{pool}']
        top = np.argsort(-S[pool], axis=1, kind='stable')[:, :5]
        rows += [[q[i]] + [c[j] for j in top[i]] for i in range(len(q))]
        top21 = np.argsort(-base[pool], axis=1, kind='stable')[:, :5]
        ch1 = int((top[:, 0] != top21[:, 0]).sum())
        chs = int((top != top21).any(1).sum())
        print(f'{args.name} {pool}：第一名和第二十一版不同 {ch1} 題，前五名有任何不同 {chs} 題（共 {len(q)} 題）', flush=True)
    new = pd.DataFrame(rows, columns=['question_id'] + [f'top_{k}' for k in range(1, 6)])
    old = sub21[sub21.question_id.str.match(r'^(pub|priv)_q_')]
    assert len(old) == 800
    if args.check:
        regen = pd.concat([old, new], ignore_index=True)
        same = regen.equals(sub21)
        print('第二十一版提交檔逐列重現：', same, flush=True)
        assert same
        return
    sub = pd.concat([old, new], ignore_index=True)
    assert len(sub) == 1600 and sub.question_id.is_unique
    for pool, pre in [('public', 'pub2'), ('private', 'priv2')]:
        part = sub[sub.question_id.str.startswith(pre + '_q_')]
        assert len(part) == 400 and part[[f'top_{k}' for k in range(1, 6)]].apply(lambda r: r.str.startswith(pre + '_p_').all() and r.is_unique, axis=1).all()
    if args.out:
        sub.to_csv(args.out, index=False)
        print('已寫出', args.out, flush=True)


if __name__ == '__main__':
    main()
