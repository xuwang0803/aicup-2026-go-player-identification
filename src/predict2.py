"""11/11 更新版測試集的提交檔：新增題（pub2_／priv2_）用這支算，原題（pub_／priv_）直接沿用 predict.py 的結果，合併成 1,600 列。
第一階段（只給 --tests --cache_out）：讀 candidates2／test2 兩池，建快取並印體檢。
第二階段（加 --v2 --sw_ref --old_csv --out）：算分數、校正、合併、檢查格式。
用法: python -I src/predict2.py --tests <tests 資料夾> --cache_out <快取> [--v2 <npz,..> --sw_ref <npz,..> --old_csv <原題提交 csv> --out <csv>]
      [--heldout <和 --v2 同順序的保留玩家 npz>] [--a 2] [--calib unbalanced] [--tau 0.1] [--rho 0.8] [--alpha 0.1] [--norm 全域|每題] [--habit 色+無色]
分數 S = 開局習慣 z + a × v2 z（多個 v2 模型先各自標準化再平均）。public、private 兩池分開計算。
給 --heldout 時 v2 用 PLDA 比對（統計量只用保留玩家估計，見 src/plda.py）；否則用 --sw_ref 的白化 cos。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import plda
from cache import build_cache, load_cache
from embed import range_means
from kgfeat import kg_scores, load_kg
from meta import hd_loglik, hd_prior
from opening import opening_scores
from predict import CALIBS, calibrate, habit_scores, report, v2_scores, zs

POOLS2 = [('public', 'pub2'), ('private', 'priv2')]


def rz(S):
    """每題自己標準化：不同盤數的題目分數尺度不同，排序只看題內。"""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def load_tests2(test_dir):
    rows, questions, cands = [], {}, {}
    for pool, pre in POOLS2:
        c = pd.read_csv(os.path.join(test_dir, f'player_identification_candidates2_{pool}.csv'))
        assert c.player_id.astype(str).str.startswith(f'{pre}_p_').all(), f'{pool} 候選庫的 player_id 前綴不對'
        for pid, sgf, col in zip(c.player_id, c.sgf_content, c.color):
            rows.append((pool, 'cand', pid, sgf, col))
        cands[pool] = list(dict.fromkeys(c.player_id))
        q = pd.read_csv(os.path.join(test_dir, f'player_identification_test2_{pool}.csv'))
        assert q.question_id.astype(str).str.startswith(f'{pre}_q_').all(), f'{pool} 題目的 question_id 前綴不對'
        questions[pool] = q.question_id.tolist()
        for _, r in q.iterrows():
            for j in range(1, int(r['num_games']) + 1):
                rows.append((pool, 'query', r['question_id'], r[f'sgf_{j}'], r[f'color_{j}']))
        print(f'{pool}2: 候選 {len(cands[pool])} 位 / {len(c):,} 盤；題目 {len(q)} 題 / {int(q.num_games.sum()):,} 盤')
    return pd.DataFrame(rows, columns=['pool', 'kind', 'key', 'sgf_content', 'color']), questions, cands


def validate_all(sub, test_dir, questions, cands):
    """對照 sample_submission 的題號；每列五人不重複、前綴和題號一致、都在該題對應的候選庫裡。"""
    sample = pd.read_csv(os.path.join(test_dir, 'sample_submission_player_v2.csv'))
    assert len(sub) == 1600 == len(sample) and set(sub.question_id) == set(sample.question_id), '題號和 sample_submission 不一致'
    assert sub.question_id.is_unique, '題號重複'
    old = {pre: set(pd.read_csv(os.path.join(test_dir, f'player_identification_candidates_{pool}.csv')).player_id)
           for pool, pre in [('public', 'pub'), ('private', 'priv')]}
    new = {pre: set(cands[pool]) for pool, pre in POOLS2}
    allc = {**old, **new}
    for _, r in sub.iterrows():
        pre = r.question_id.split('_q_')[0]
        ids = [r[f'top_{k}'] for k in range(1, 6)]
        assert len(set(ids)) == 5, f'{r.question_id} 五個人選有重複'
        assert all(isinstance(i, str) and i.startswith(pre + '_p_') and i in allc[pre] for i in ids), f'{r.question_id} 填了別池或不存在的玩家'
    print(f'格式檢查通過：{len(sub)} 列，題號和 sample_submission 相同，每列五人不重複、前綴一致、都在對應的候選庫')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tests', required=True)
    ap.add_argument('--cache_out', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--old_csv', default='')
    ap.add_argument('--v2', default='')
    ap.add_argument('--sw_ref', default='')
    ap.add_argument('--heldout', default='')
    # PLDA 統計量來源：held＝保留玩家；cands＝兩池候選合併（違反官方 Q10「兩池候選不得混用」，只留著重現舊版）；
    # pool＝每池只用自己的候選（全部 10 盤）、兩池分開估計；held+pool＝保留玩家加上本池候選
    ap.add_argument('--stats', default='held', choices=['held', 'cands', 'held+cands', 'pool', 'held+pool'])
    ap.add_argument('--held_max', type=int, default=0)  # 保留玩家每人最多取幾盤（0＝全部；自我測驗用 40）
    ap.add_argument('--hd_b', type=float, default=0.0)  # 讓先比例對數機率的權重（src/meta.py，先驗只用本池候選；0＝不用）
    ap.add_argument('--opp', default='')  # 對手那一邊的分段向量（experiments/embed_opp.py 的輸出），可多個
    ap.add_argument('--opp_c', type=float, default=1.0)  # 對手 PLDA（每題標準化後）的權重
    ap.add_argument('--ttf', default='')  # 候選池微調的分數（src/ttf.py 的輸出，每池各自微調），可多個
    ap.add_argument('--ttf_g', type=float, default=2.0)  # 候選池微調分數（每題標準化後）的權重
    # 候選分類頭分組（src/head.py 的輸出）：「權重@檔案,檔案;權重@檔案」，每組各頭分數每題標準化後平均、再每題標準化乘權重
    ap.add_argument('--head_groups', default='')
    ap.add_argument('--dump_comp', default='')  # 另存每池各成分的分數矩陣（診斷用，不影響輸出）
    ap.add_argument('--open_g', type=float, default=0.0)  # 開局落點習慣＋個人定式庫（src/opening.py，每題標準化後）的權重；0＝不用
    ap.add_argument('--open_book_j', type=int, default=3)  # 個人定式庫用到目標玩家的前幾手
    ap.add_argument('--open_pos', action='store_true')  # 定式庫改用「盤面」當鍵（預設是之前的整串著手）
    ap.add_argument('--kg', default='')  # KataGo 段位特徵檔（experiments/katago_feats.py 的輸出），可多個，要涵蓋兩池全部候選與題目
    ap.add_argument('--kg_g', type=float, default=0.0)  # KataGo 段位特徵 PLDA（src/kgfeat.py，每題標準化後）的權重；前面的總分會先每題標準化
    ap.add_argument('--kg_alpha', type=float, default=0.1)  # KataGo PLDA 的白化穩定項
    ap.add_argument('--kg_hits', action='store_true')  # KataGo 特徵再加每段「實際落子是最高機率」的比例
    ap.add_argument('--kg_opp', default='')  # 對手那一邊的 KataGo 特徵檔（katago_feats.py --side opp），接在自己的特徵後面一起估 PLDA
    ap.add_argument('--kg_opp_hits', action='store_true')  # 對手特徵也加命中比例（預設只取 log 機率）
    ap.add_argument('--k_to', default='')  # 和 --v2 同順序，每個模型的向量取到第幾手（0＝整盤）；只練開局的模型用 40
    ap.add_argument('--k_from', default='')  # 和 --v2 同順序，每個模型的向量從第幾手起（預設 7）；中盤專練模型用 40（配 --k_to 100）
    ap.add_argument('--a_by_k', default='')  # 依每題盤數給不同的 a，例如 1:4,2:6,3:8,5:12；沒列到的盤數用 --a
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--norm', default='全域', choices=['全域', '每題'])
    ap.add_argument('--a', type=float, default=2.0)
    ap.add_argument('--calib', default='unbalanced', choices=CALIBS)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--rho', type=float, default=0.8)
    ap.add_argument('--whiten', type=float, default=0.001)
    ap.add_argument('--habit', default='色+無色', choices=['色', '無色', '色+無色'])
    ap.add_argument('--habit_indep', action='store_true')  # 開局習慣的 IDF 與標準化只用本池候選估，每題分數不受其他題目影響
    ap.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'split', 'habits2_weights.json'))
    args = ap.parse_args()

    games, questions, cands = load_tests2(args.tests)
    if not os.path.exists(args.cache_out):
        build_cache(games, args.cache_out, nproc=14, chunk=200)
    idx, states, moves = load_cache(args.cache_out)
    assert len(idx) == len(games) and (idx.key.values == games.key.values).all(), '快取和測試檔對不上，請換一個新的 cache_out'
    for pool, _ in POOLS2:
        for kind in ['cand', 'query']:
            s = idx[(idx.pool == pool) & (idx.kind == kind)]
            print(f'  [{pool}2/{kind}] {len(s):,} 盤 | 顏色 {s.color.value_counts().to_dict()} | 手數中位數 {int(s.n_moves.median())} | 擺子局 {int((s.n_setup > 0).sum())} | '
                  f'含 pass {int((s.n_pass > 0).sum())} | 非黑白交替 {int((s.alternating == 0).sum())} | 重播失敗 {int((s.ok == 0).sum())} | HD {s.hd.value_counts().head(4).to_dict()}')
    if not args.v2:
        return
    with open(args.weights) as f:
        w = json.load(f)
    models = []
    kt = [int(x) or None for x in args.k_to.split(',')] if args.k_to else [None] * len(args.v2.split(','))
    kf = [int(x) for x in args.k_from.split(',')] if args.k_from else [7] * len(kt)
    assert len(kt) == len(kf) == len(args.v2.split(',')), '--k_to、--k_from 的個數要和 --v2 一樣'
    for p, k_from, k_to in zip(args.v2.split(','), kf, kt):
        d = np.load(p, allow_pickle=True)
        assert (d['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), f'{p} 和測試快取的棋局順序對不上'
        models.append(range_means(d['sums'], d['counts'], d['edges'], k_from, k_to) * 2)
    ckpts = [str(np.load(p, allow_pickle=True)['ckpt']) for p in args.v2.split(',')]
    opps = []
    for p in filter(None, args.opp.split(',')):
        e = np.load(p, allow_pickle=True)
        assert bool(e['opp']) and (e['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), f'{p} 不是對手向量，或和測試快取的棋局順序對不上'
        opps.append(range_means(e['sums'], e['counts'], e['edges'], 7, None)[0])
    ocol = np.where(idx.color.values == 'B', 'W', 'B')
    hdv = idx.hd.values.astype(int)
    ttfs = [np.load(p, allow_pickle=True) for p in filter(None, args.ttf.split(','))]
    hgroups = [(float(part.split('@', 1)[0]), [np.load(p, allow_pickle=True) for p in part.split('@', 1)[1].split(',')])
               for part in filter(None, args.head_groups.split(';'))]
    KF = load_kg(args.kg.split(','), len(idx), args.kg_hits)[0] if args.kg_g else None
    if args.kg_g and args.kg_opp:
        KF = np.concatenate([KF, load_kg(args.kg_opp.split(','), len(idx), args.kg_opp_hits)[0]], 1)
    sws, stats, Y = None, None, None
    col = idx.color.values
    if args.heldout:
        idx_tr = load_cache('data/cache/train')[0]
        held, sel = [], None
        for p, ck, k_from, k_to in zip(args.heldout.split(','), ckpts, kf, kt):
            if 'held' not in args.stats:
                held.append(None)
                continue
            d = np.load(p, allow_pickle=True)
            assert str(d['ckpt']) == ck, '--heldout 的模型順序要和 --v2 一致'
            X, ok = range_means(d['sums'], d['counts'], d['edges'], k_from, k_to)
            info = idx_tr.iloc[d['rows']]
            keep = ok & (info.hd.values <= 1) & (info.n_moves.values >= 100)
            if args.held_max:  # 每人最多取 held_max 盤；各模型的保留玩家棋局相同，只抽一次
                if sel is None:
                    rng, kk = np.random.default_rng(0), np.flatnonzero(keep)
                    pk = info.player_id.values[kk]
                    sel = np.sort(np.concatenate([rng.permutation(kk[pk == q])[:args.held_max] for q in np.unique(pk)]))
                keep = np.zeros(len(keep), bool)
                keep[sel] = True
            held.append((X[keep], info.player_id.values[keep].astype(str), info.color.values[keep]))

        def fit_stats(rc):
            out = []
            for m, h in zip(models, held):
                parts = ([h] if h is not None else []) + ([(m[0][rc], idx.key.values[rc].astype(str), col[rc])] if rc is not None else [])
                out.append(plda.fit(np.concatenate([a for a, _, _ in parts]).astype(np.float64), np.concatenate([b for _, b, _ in parts]),
                                    np.concatenate([c for _, _, c in parts]), args.alpha))
            return out

        if 'pool' not in args.stats:  # held 或兩池合併：統計量只估一次
            stats = fit_stats(np.flatnonzero(idx.kind.values == 'cand') if 'cands' in args.stats else None)
            Y = [plda.transform(m[0].astype(np.float64), col, st) for m, st in zip(models, stats)]
    else:
        refs = [np.load(p, allow_pickle=True) for p in args.sw_ref.split(',')]
        assert [str(r['ckpt']) for r in refs] == ckpts, '--sw_ref 的模型順序要和 --v2 一致'
        sws = [r['Sw'] for r in refs]
    print(f'v2 模型 {len(models)} 個（{"PLDA " + args.stats if args.heldout else "白化 cos"}）：{ckpts}')

    okv = idx.ok.to_numpy().astype(bool)
    out = []
    comp = {}
    for pool, _ in POOLS2:
        sub = idx[idx.pool == pool]
        cg = [sub.index[(sub.kind == 'cand') & (sub.key == p)].tolist() for p in cands[pool]]
        qg = [sub.index[(sub.kind == 'query') & (sub.key == q)].tolist() for q in questions[pool]]
        cg = [[r for r in g if okv[r]] or g for g in cg]
        qg = [[r for r in g if okv[r]] or g for g in qg]
        hs = {}
        if args.habit in ('色', '色+無色'):
            hs['色'] = habit_scores(idx, moves, cg, qg, w, indep=args.habit_indep)
        if args.habit in ('無色', '色+無色'):
            hs['無色'] = habit_scores(idx, moves, cg, qg, w, strip=True, indep=args.habit_indep)
        S_h = sum(zs(v) for v in hs.values())
        nz = zs if args.norm == '全域' else rz
        if args.heldout and 'pool' in args.stats:  # 本池候選的全部盤，另一池完全不用（官方 Q10）
            stats = fit_stats(sub.index[sub.kind == 'cand'].to_numpy())
            Y = [plda.transform(m[0].astype(np.float64), col, st) for m, st in zip(models, stats)]
        if args.heldout:
            S_v = sum(nz(plda.scores(y, cg, qg, st['lam'])) for y, st in zip(Y, stats)) / len(Y)
        else:
            S_v = v2_scores(models, cg, qg, args.whiten, sws)
        abk = {int(k): float(v) for k, v in (kv.split(':') for kv in args.a_by_k.split(','))} if args.a_by_k else {}
        a = np.array([abk.get(len(g), args.a) for g in qg])[:, None] if abk else args.a
        S = nz(S_h) + a * nz(S_v)
        if args.dump_comp:
            comp.update({f'Sh|{pool}': nz(S_h), f'Sv|{pool}': nz(S_v), f'k|{pool}': np.array([len(g) for g in qg]),
                         f'a|{pool}': np.broadcast_to(np.asarray(a, dtype=np.float64).reshape(-1, 1), (len(qg), 1))[:, 0]})
        if args.hd_b:  # 讓先比例：先驗只用本池候選
            hdm = hd_loglik(cg, qg, hdv, *hd_prior(cg, hdv))
            S = S + args.hd_b * hdm
            if args.dump_comp:
                comp[f'hd|{pool}'] = hdm
        if opps:  # 對手 PLDA：統計量只用本池候選的全部盤
            rc = np.concatenate(cg)
            zo = []
            for O in opps:
                st = plda.fit(O[rc].astype(np.float64), idx.key.values[rc].astype(str), ocol[rc], args.alpha)
                zo.append(rz(plda.scores(plda.transform(O.astype(np.float64), ocol, st), cg, qg, st['lam'])))
            zom = rz(sum(zo) / len(zo))
            S = S + args.opp_c * zom
            if args.dump_comp:
                comp[f'opp|{pool}'] = zom
        if args.dump_comp:
            comp[f'B|{pool}'] = S.copy()
        if ttfs:  # 候選池微調：每池各自微調（src/ttf.py），題目與候選順序要和這裡完全一致
            zt = []
            for t in ttfs:
                assert list(t[f'q_{pool}']) == questions[pool] and list(t[f'c_{pool}']) == cands[pool], '微調分數的題目或候選順序對不上'
                zt.append(rz(t[f'S_{pool}'].astype(np.float64)))
            S = S + args.ttf_g * rz(sum(zt) / len(zt))
        for gi, (gm, ts) in enumerate(hgroups):  # 候選分類頭：每池各自訓練（src/head.py），題目與候選順序要和這裡完全一致
            zt = []
            for t in ts:
                assert list(t[f'q_{pool}']) == questions[pool] and list(t[f'c_{pool}']) == cands[pool], '分類頭分數的題目或候選順序對不上'
                zt.append(rz(t[f'S_{pool}'].astype(np.float64)))
            zg = rz(sum(zt) / len(zt))
            S = S + gm * zg
            if args.dump_comp:
                comp[f'h{gi}|{pool}'] = zg
        if args.open_g:  # 開局落點習慣＋個人定式庫：只用本池候選盤（官方 Q10）
            Om = rz(opening_scores(idx, moves, cg, qg, book_j=args.open_book_j, states=states if args.open_pos else None))
            S = S + args.open_g * Om
            if args.dump_comp:
                comp[f'O|{pool}'] = Om
        if args.kg_g:  # KataGo 段位特徵：前面的總分先每題標準化再相加（不受總分尺度隨盤數變化影響）；統計量只用本池候選盤（官方 Q10）
            Zm = rz(kg_scores(KF, idx.key.values.astype(str), col, cg, qg, args.kg_alpha))
            S = rz(S) + args.kg_g * Zm
            if args.dump_comp:
                comp[f'Z|{pool}'] = Zm
        if args.dump_comp:
            comp[f'S|{pool}'] = S.copy()
        assert np.isfinite(S).all(), f'[{pool}2] 分數有 NaN 或無限大'
        Rk, pmax = calibrate(S, args.calib, args.tau, args.rho)
        report(f'[{pool}2] 新題（a={args.a_by_k or args.a}、讓先 b={args.hd_b}、對手 {len(opps)} 個 c={args.opp_c}）', S, Rk, pmax, args.calib)
        top = np.argsort(-Rk, axis=1)[:, :5]
        for qi, q in enumerate(questions[pool]):
            out.append([q] + [cands[pool][j] for j in top[qi]])
    new = pd.DataFrame(out, columns=['question_id'] + [f'top_{k}' for k in range(1, 6)])
    old = pd.read_csv(args.old_csv)
    assert len(old) == 800 and old.question_id.str.match(r'^(pub|priv)_q_').all(), '--old_csv 要是原題 800 列'
    subm = pd.concat([old, new], ignore_index=True)
    validate_all(subm, args.tests, questions, cands)
    subm.to_csv(args.out, index=False)
    print('已寫出', args.out)
    if args.dump_comp:
        np.savez(args.dump_comp, questions_public=np.array(questions['public']), questions_private=np.array(questions['private']),
                 cands_public=np.array(cands['public']), cands_private=np.array(cands['private']), **comp)
        print('各成分分數另存到', args.dump_comp)


if __name__ == '__main__':
    main()
