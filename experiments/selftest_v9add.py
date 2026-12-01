"""候選池自我測驗：在第九版上加入新模型（向量及／或分類頭），和第九版成對比較。
第九版＝rz(第四版基準[舊開局習慣每題獨立] + 4×E17 兩顆 + 4×六個 sg + 2×六個 sg 第 100 手以後 + 2×開局) + 1.25×KataGo（自己 30 維＋對手 15 維，α0.01）。
新模型的向量：--base_new（selftest_add.py --habit_indep --save_base 加上新模型的輸出）；分類頭：--heads（selftest_head.py --save_heads 的輸出）。
--join「組=頭,頭;組=頭」把新分類頭加進現有的組（權重不變）；--sep 把新分類頭各自另成一組，權重試 --gammas。
用法: python -I experiments/selftest_v9add.py --heads runs/heads_sgM8.npz [--base_new runs/base_v4i_sgM8_S.npz] [--join "sg=sgM8;C6=sgM8C"] [--sep sgM8,sgM8C]
--pre「組=頭」先把分類頭加進基準（第十版是 --pre "sg=sgM8"，--heads 要包含 runs/heads_sgM8.npz），其他設定都和這個基準比。
"""
import argparse
import sys

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np

from cache import load_cache
from kgfeat import kg_scores, load_kg
from selftest_open import V5, qscore, rz
from selftest_v6add import OPEN_CACHE, report, splits

R = 'runs/'
K = R + 'kg/'
V9 = dict(V5, E17=(4, ['sgE17', 'sgE17b']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heads', default='')
    ap.add_argument('--base_new', default='')
    ap.add_argument('--join', default='')
    ap.add_argument('--sep', default='')
    ap.add_argument('--gammas', default='1,2,3')
    ap.add_argument('--pre', default='')  # 基準先把這些分類頭加進現有的組（例如第十版："sg=sgM8"），格式同 --join，分類頭檔要放進 --heads
    ap.add_argument('--pre_new', default='')  # 基準另加新的組「組名@權重=頭,頭」（第十二版：--pre_new "短段@2=sgM8,sgM4"），分類頭檔要放進 --heads
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--base', default=R + 'base_v4i_S.npz')  # 基準的第四版分數；第十一版用 runs/base_v4i_sgE17M8_S.npz（配 --pre "sg=sgM8;E17=sgE17M8"）
    args = ap.parse_args()
    idx = load_cache('data/cache/tests_1111')[0]
    n = len(idx)
    keys, col = idx.key.to_numpy(dtype=str), idx.color.values
    F = np.concatenate([load_kg([K + 'feats_pub_cand.npz', K + 'feats_pri_all.npz'], n, hits=True)[0],
                        load_kg([K + 'feats_pub_cand_opp.npz', K + 'feats_pri_all_opp.npz'], n, hits=False)[0]], 1)
    B0 = np.load(args.base)
    B1 = np.load(args.base_new) if args.base_new else None
    H = {}
    for f in [R + 'heads_phase.npz', R + 'heads_late.npz', R + 'heads_e17b.npz'] + [x for x in args.heads.split(',') if x]:
        with np.load(f) as h:
            H.update({k: h[k] for k in h.files})
    O = np.load(OPEN_CACHE)
    pre = [(p.split('=')[0], p.split('=')[1].split(',')) for p in args.pre.split(';') if p]
    V = dict(V9, **{g: (V9[g][0], V9[g][1] + hs) for g, hs in pre})
    pre_new = [(p.split('=')[0].split('@'), p.split('=')[1].split(',')) for p in args.pre_new.split(';') if p]
    V.update({g: (float(w), hs) for (g, w), hs in pre_new})
    ref = '第九版' + ''.join(f'+{h}' for _, hs in pre for h in hs) + ''.join(f'+{g}組' for (g, _), _ in pre_new)
    configs = {ref: (B0, V)}
    if B1 is not None:
        configs['+向量'] = (B1, V)
    joins = [(p.split('=')[0], p.split('=')[1].split(',')) for p in args.join.split(';') if p]
    for g, hs in joins:
        configs[f'{"、".join(hs)} 加進 {g} 組'] = (B0, dict(V, **{g: (V[g][0], V[g][1] + hs)}))
    if len(joins) > 1:
        configs['全部加進現有的組'] = (B0, dict(V, **{g: (V[g][0], V[g][1] + hs) for g, hs in joins}))
    if joins and B1 is not None:
        configs['+向量、全部加進現有的組'] = (B1, dict(V, **{g: (V[g][0], V[g][1] + hs) for g, hs in joins}))
    for h in [x for x in args.sep.split(',') if x]:
        for gm in [float(x) for x in args.gammas.split(',')]:
            configs[f'+{h} 另一組 γ{gm:g}'] = (B0, dict(V, **{'新' + h: (gm, [h])}))
    used = sorted({h for _, gs in configs.values() for _, hs in gs.values() for h in hs})
    res = {}
    for (p, d, k), (cg, qg) in splits(idx, args.draws).items():
        key = f'{p}|{d}|{k}'
        Zh = {h: rz(H[f'{h}|1500|{key}'].astype(np.float64)) for h in used}
        Z = rz(kg_scores(F, keys, col, cg, qg, 0.01))
        for name, (B, groups) in configs.items():
            heads = sum(gm * rz(sum(Zh[h] for h in hs) / len(hs)) for gm, hs in groups.values())
            res.setdefault(name, {})[p, d, k] = qscore(rz(B[key].astype(np.float64) + heads + 2 * O[key]) + 1.25 * Z)
    units = [(p, d) for p in ['public', 'private'] for d in range(args.draws)]
    print(f'{len(units)} 個單位；差＝對{ref}的成對差（加入標準：差 ≥ +0.001、> 2 倍標準誤、6 個單位至少 5 個較高）')
    report(res, units, ref)


if __name__ == '__main__':
    main()
