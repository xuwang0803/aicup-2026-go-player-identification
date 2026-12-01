"""產生正式提交檔（submission_player.csv），並自動檢查格式。
用法: python -I src/predict.py --tests <官方測試資料夾> --cache_out <快取資料夾> --out <提交檔.csv>
      [--v2 <embed_buckets.py 產生的 npz，多個模型用逗號隔開>] [--whiten 0.001] [--c_from 7] [--q_from 7] [--old_ref <舊版測試資料夾>]
      [--a_old 0.5] [--a_new 1] [--calib_old cap] [--calib_new unbalanced] [--tau 0.1] [--rho 0.8]
public 與 private 兩池分開計算，絕不混用（IDF 也是各池自己算）。
分數 S = 開局習慣 z 分數 + a × v2 z 分數（多個 v2 模型先各自標準化再平均）。
有 --old_ref 時，依「整組棋譜的落子序列是否和舊版某一題完全相同」把題目分成舊題、新題兩塊，各自合併、各自校正：
  none 不校正；balanced 一對一校正（每位候選被分到的總量相同，Sinkhorn）；
  unbalanced 放寬版（只部分拉平每位候選被選中的次數；調查流程的模擬中，題目結構不明時最大損失最小）；
  cap 每位候選至多分到 1 題（題數少於候選數時用；題數不少於候選數時自動改用 balanced）。
舊候選全部還在時，舊題只在舊候選之間校正（候選變多也不會把舊題推給新加的人）；重播失敗（ok=0）的盤不拿來算分。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from cache import MOVE_RE, build_cache, load_cache
from embed import range_means
from habits2 import GROUPS, game_matrices, group_sims

POOLS = [('public', 'pub'), ('private', 'priv')]
CALIBS = ['none', 'balanced', 'unbalanced', 'cap']


def load_tests(test_dir):
    rows, questions, cands = [], {}, {}
    for pool, pre in POOLS:
        c = pd.read_csv(os.path.join(test_dir, f'player_identification_candidates_{pool}.csv'))
        assert c.player_id.astype(str).str.startswith(f'{pre}_p_').all(), f'{pool} 候選庫的 player_id 前綴不對'
        for pid, sgf, col in zip(c.player_id, c.sgf_content, c.color):
            rows.append((pool, 'cand', pid, sgf, col))
        cands[pool] = list(dict.fromkeys(c.player_id))
        q = pd.read_csv(os.path.join(test_dir, f'player_identification_test_{pool}.csv'))
        assert q.question_id.astype(str).str.startswith(f'{pre}_').all(), f'{pool} 題目的 question_id 前綴不對'
        questions[pool] = q.question_id.tolist()
        for _, r in q.iterrows():
            for j in range(1, int(r['num_games']) + 1):
                rows.append((pool, 'query', r['question_id'], r[f'sgf_{j}'], r[f'color_{j}']))
        print(f'{pool}: 候選 {len(cands[pool])} 位 / {len(c):,} 盤；題目 {len(q)} 題 / '
              f'{int(q.num_games.sum()):,} 盤（每題 {q.num_games.min()}～{q.num_games.max()} 盤）')
    ss = os.path.join(test_dir, 'sample_submission_player.csv')
    if os.path.exists(ss):  # 題目若分散在其他檔案，這裡會發現提交檔缺題
        assert set(pd.read_csv(ss).question_id) == {x for v in questions.values() for x in v}, \
            'sample_submission 的題號和讀到的題目不一致，請先檢查測試資料夾的檔案'
    games = pd.DataFrame(rows, columns=['pool', 'kind', 'key', 'sgf_content', 'color'])
    return games, questions, cands


def validate(sub, questions, cands):
    allq = [q for pool, _ in POOLS for q in questions[pool]]
    assert len(sub) == len(allq), f'列數 {len(sub)} 不等於題數 {len(allq)}'
    assert sub.question_id.tolist() == allq, '題號順序或內容與官方檔不一致'
    pool_of = {q: pool for pool, _ in POOLS for q in questions[pool]}
    cset = {pool: set(v) for pool, v in cands.items()}
    for _, r in sub.iterrows():
        ids = [r[f'top_{k}'] for k in range(1, 6)]
        assert len(set(ids)) == 5, f'{r.question_id} 五個人選有重複'
        assert all(i in cset[pool_of[r.question_id]] for i in ids), f'{r.question_id} 填了別池或不存在的玩家'
    print(f'格式檢查通過：{len(sub)} 列，每列 5 位不重複、且都屬於同一池的候選玩家')


def diagnose(idx, moves, games, pool):
    """新測試集體檢：判斷棋盤是否被旋轉、格式是否和訓練集一樣。"""
    for kind in ['cand', 'query']:
        sub = idx[(idx.pool == pool) & (idx.kind == kind)]
        firsts = [int(moves[o]) % 361 for o, n in zip(sub.offset, sub.n_moves) if n > 0]
        vc = pd.Series(firsts).value_counts(normalize=True).head(4)
        sgf_xy = lambda p: chr(97 + p % 19) + chr(97 + 18 - p // 19)  # 內部編號轉回棋譜座標（訓練集 pd 約 55%）
        print(f'  [{pool}/{kind}] {len(sub):,} 盤 | 第一手最常見落點 ' +
              ', '.join(f'{sgf_xy(k)}:{v:.1%}' for k, v in vc.items()) +
              f' | 手數中位數 {int(sub.n_moves.median())} | 擺子局 {int((sub.n_setup > 0).sum())} | '
              f'含 pass {int((sub.n_pass > 0).sum())} | 非黑白交替 {int((sub.alternating == 0).sum())} | '
              f'不合法 {int((sub.ok == 0).sum())} | HD 分布 {sub.hd.value_counts().head(4).to_dict()}')
    g = games[games.pool == pool]
    dup = g[g.kind == 'query'].sgf_content.isin(set(g[g.kind == 'cand'].sgf_content))
    print(f'  [{pool}] 題目棋譜與候選庫棋譜完全相同的有 {int(dup.sum())} 盤')


def move_keys(games):
    """每盤棋的落子序列。標頭屬性改動、節點之間的空白或換行都認得出同一盤；
    節點內有空白（例如「; B[pd]」）時抓不到落子，這時快取的手數也會是 0，體檢看得出來。"""
    return games.sgf_content.map(lambda s: ''.join(c + xy for c, xy in MOVE_RE.findall(s)))


def fingerprints(games):
    """每池每一題、每一位候選的棋譜集合（用落子序列比對，題號或玩家編號改了也認得出來）。"""
    fp = {}
    for (pool, kind, _), g in move_keys(games).groupby([games.pool, games.kind, games.key], sort=False):
        fp.setdefault((pool, kind), set()).add(frozenset(g))
    return fp


def zs(S):
    return (S - S.mean()) / (S.std() + 1e-12)


def habit_scores(idx, moves, cg, qg, w, strip=False, indep=False):
    rows = np.array(sorted(r for g in cg + qg for r in g))
    local = {r: i for i, r in enumerate(rows)}
    mats = game_matrices(idx, moves, rows, strip)
    sims = group_sims(mats, [[local[r] for r in g] for g in cg], [[local[r] for r in g] for g in qg], indep)
    return sum(w[k] * sims[k] for k in GROUPS if w.get(k))


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def v2_scores(models, cg, qg, alpha=0.0, sws=None):
    """每盤先平均窗口、各盤再等權平均，比負 l2 距離；多個模型各自標準化後平均。
    models: 每個模型的 (候選用每盤平均, 是否有窗口, 題目用每盤平均, 是否有窗口)。
    alpha > 0：用「同一人不同局」的共變異數 Sw 做白化（加 alpha 倍的對角穩定項），每盤單位化後平均，再比 cos。
    sws：每個模型預先算好的 Sw（src/make_sw.py，保留玩家兩色合併）；None 時用候選池估計。"""
    def mean(m, ok, groups):
        fill = m[ok].mean(0)  # 整組都沒有窗口時用中性值
        return np.stack([m[g][ok[g]].mean(0) if ok[g].any() else fill for g in groups])

    out = []
    for i, (m_c, ok_c, m_q, ok_q) in enumerate(models):
        if alpha:
            gs = [np.asarray(g)[ok_c[g]] for g in cg]
            G = np.concatenate([m_c[g] for g in gs])
            if sws is None:
                D = G - np.concatenate([np.repeat(m_c[g].mean(0, keepdims=True), len(g), 0) for g in gs if len(g)])
                Sw = D.T @ D / len(G)
            else:
                Sw = sws[i]
            ev, V = np.linalg.eigh(Sw + alpha * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
            Wm, mu = V @ np.diag(ev ** -0.5) @ V.T, G.mean(0)
            m_c, m_q = unit((m_c - mu) @ Wm), unit((m_q - mu) @ Wm)
            out.append(zs(unit(mean(m_q, ok_q, qg)) @ unit(mean(m_c, ok_c, cg)).T))
            continue
        C, Q = mean(m_c, ok_c, cg), mean(m_q, ok_q, qg)
        D = (Q ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * Q @ C.T
        out.append(zs(-D))
    return sum(out) / len(out)


def calibrate(S, mode, tau, rho, iters=1000):
    """回傳排序用分數（每列越大越前面）與每題校正後分配的最大值（不是答對機率，只能在同一設定下相對比較）。
    tau 以 S 的標準差為單位。
    balanced：每題分配總和為 1，每位候選被分到的總量都是 題數/候選數（Sinkhorn）。
    unbalanced：候選那一側只做部分拉平（rho=1 等於 balanced，rho=0 等於不校正）。
    cap：每位候選被分到的總量不超過 1（每人至多一題，題數較少時不會硬塞給沒被選的人）。
         題數不少於候選數時直接改用 balanced（兩者的解相同，但 cap 收斂慢：舊題 1,000 次迭代後 private 仍有 1 題沒收斂）。"""
    if mode == 'cap' and S.shape[0] >= S.shape[1]:
        mode = 'balanced'
    L = zs(S) / tau
    L -= L.max(1, keepdims=True)
    if mode != 'none':
        K = np.exp(L)
        b = S.shape[0] / S.shape[1]
        v, prev = np.ones(S.shape[1]), np.ones(S.shape[1])
        for _ in range(iters):
            u = 1.0 / (K @ v)
            if mode == 'cap':  # Bregman–Dykstra：不等式限制要保留上一輪的修正量（Benamou et al. 2015）
                vin = v / prev
                cs = vin * (K.T @ u)
                prev = np.minimum(cs, 1.0) / cs
                v = vin * prev
            else:
                v = (b / (K.T @ u)) ** (1.0 if mode == 'balanced' else rho)
        L = L + np.log(v)[None, :]
    P = np.exp(L - L.max(1, keepdims=True))
    return (S if mode == 'none' else L), (P / P.sum(1, keepdims=True)).max(1)


def report(label, S, R, pmax, mode):
    raw, cal = S.argmax(1), R.argmax(1)
    mnn = (S.argmax(0)[raw] == np.arange(len(S))).mean()
    msg = (f'  {label} {len(S)} 題 × {S.shape[1]} 位候選（校正 {mode}）：不校正時第一名涵蓋 {len(set(raw))} 位、'
           f'最多 {np.bincount(raw).max()} 題撞同一位、互為最近 {mnn:.1%}')
    if mode != 'none':
        msg += (f'；校正後涵蓋 {len(set(cal))} 位、第一名改變 {int((raw != cal).sum())} 題、'
                f'分配最大值 <0.5 有 {int((pmax < 0.5).sum())} 題、<0.9 有 {int((pmax < 0.9).sum())} 題（不是答對機率）')
    print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tests', required=True)
    ap.add_argument('--cache_out', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--v2', default='')
    ap.add_argument('--old_ref', default='')
    ap.add_argument('--a_old', type=float, default=0.5)
    ap.add_argument('--a_new', type=float, default=1.0)
    ap.add_argument('--calib_old', default='cap', choices=CALIBS)
    ap.add_argument('--calib_new', default='unbalanced', choices=CALIBS)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--tau_new', type=float, default=0)  # 新題另用的 tau（0＝同 --tau）；每題 1～3 盤時 0.3 較好
    ap.add_argument('--rho', type=float, default=0.8)
    ap.add_argument('--whiten', type=float, default=0.001)  # 執黑模擬考 α 0.0003～0.001 最好
    ap.add_argument('--sw_ref', default='')  # 和 --v2 同順序的 make_sw.py 輸出；不給時 Sw 用候選池估計（執白題對執黑候選時接近亂猜）
    ap.add_argument('--xc_models', default='')  # 跨色題的 v2 只用這幾個模型（--v2 裡的位置，從 0 起，逗號隔開）；空＝全部
    ap.add_argument('--xc_whiten', type=float)  # 跨色題的白化 α；不給＝同 --whiten（11/11 起跨色題用 P 加多個 sg 時保留白化較好，不要給 0）
    ap.add_argument('--new_cols', default='')  # 池名（public、private，逗號隔開）：這些池的新題只在新加的候選之間排名與校正
    ap.add_argument('--c_from', type=int, default=7)
    ap.add_argument('--q_from', type=int, default=7)
    ap.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'split', 'habits2_weights.json'))
    args = ap.parse_args()
    new_cols = set(filter(None, args.new_cols.split(',')))
    assert new_cols <= {p for p, _ in POOLS} and (not new_cols or args.old_ref), '--new_cols 只能寫 public、private，而且要搭配 --old_ref'
    assert args.xc_whiten is None or args.xc_whiten >= 0, '--xc_whiten 不能是負數'

    games, questions, cands = load_tests(args.tests)
    if not os.path.exists(args.cache_out):
        build_cache(games, args.cache_out, nproc=14, chunk=500)
    idx, _, moves = load_cache(args.cache_out)
    assert len(idx) == len(games) and (idx.key.values == games.key.values).all(), '快取和測試檔對不上，請換一個新的 cache_out'
    with open(args.weights) as f:
        w = json.load(f)
    print('開局習慣合併權重:', {k: v for k, v in w.items() if v})
    models = []
    for p in filter(None, args.v2.split(',')):
        d = np.load(p, allow_pickle=True)  # 自己的 embed_buckets.py 產生的檔案；早期版本把 key 存成 object 陣列
        assert (d['key'].astype(str) == idx.key.to_numpy(dtype=str)).all(), f'{p} 和測試快取的棋局順序對不上'
        print(f'v2 模型 {d["ckpt"]}：候選從第 {args.c_from + 1} 手起、題目從第 {args.q_from + 1} 手起')
        models.append(range_means(d['sums'], d['counts'], d['edges'], args.c_from) +
                      range_means(d['sums'], d['counts'], d['edges'], args.q_from))
    sws = None
    if args.sw_ref:
        refs = [np.load(p) for p in args.sw_ref.split(',')]
        ckpts = [str(np.load(p, allow_pickle=True)['ckpt']) for p in filter(None, args.v2.split(','))]
        assert [str(r['ckpt']) for r in refs] == ckpts, '--sw_ref 的模型順序要和 --v2 一致'
        sws = [r['Sw'] for r in refs]
        sizes = '、'.join('%d 人 %s 盤' % (int(r['n_players']), f"{int(r['n_games']):,}") for r in refs)
        print(f'白化 Sw 改用保留玩家估計（{sizes}）')
    old_fp = None
    if args.old_ref:
        print('舊版測試檔：')
        old_fp = fingerprints(load_tests(args.old_ref)[0])
    mk = move_keys(games).values

    out = []
    for pool, _ in POOLS:
        diagnose(idx, moves, games, pool)
        sub = idx[idx.pool == pool]
        cg = [sub.index[(sub.kind == 'cand') & (sub.key == p)].tolist() for p in cands[pool]]
        qg = [sub.index[(sub.kind == 'query') & (sub.key == q)].tolist() for q in questions[pool]]
        is_old, old_c, old_mode = np.zeros(len(qg), bool), np.ones(len(cg), bool), args.calib_old
        if old_fp:
            is_old = np.array([frozenset(mk[g]) in old_fp[(pool, 'query')] for g in qg])
            hit = np.array([frozenset(mk[g]) in old_fp[(pool, 'cand')] for g in cg])
            n_old_c = len(old_fp[(pool, 'cand')])
            print(f'  [{pool}] 舊題 {int(is_old.sum())} 題、新題 {int((~is_old).sum())} 題；'
                  f'候選 {len(cg)} 位，其中與舊版完全相同的 {int(hit.sum())} 位（舊版共 {n_old_c} 位）')
            if hit.sum() == n_old_c:
                old_c = hit  # 舊候選全部還在：舊題的答案只可能是他們，校正只在這些人之間做
            elif is_old.any() and len(cg) != n_old_c:
                old_mode = 'unbalanced'
                print(f'  警告：[{pool}] 舊候選沒有全部出現、候選人數也變了，舊題改在全部候選上用 unbalanced 校正')
            elif is_old.any():
                print(f'  警告：[{pool}] 候選人數和舊版相同，但有些候選的棋譜變了，舊題仍在全部候選上用 {old_mode} 校正')
        xq = np.zeros(len(qg), bool)  # 跨色題：題目的棋局全是候選沒有的顏色
        if (~is_old).any():  # 新題體檢：決定 a、校正方式、q_from 之前先看格式
            new_q = np.flatnonzero(~is_old)
            sizes = [len(qg[i]) for i in new_q]
            ng = idx.loc[np.concatenate([qg[i] for i in new_q])]
            cc = idx.loc[np.concatenate(cg)].color.value_counts().to_dict()
            mix = sum(len(set(idx.color.values[qg[i]])) > 1 for i in new_q)
            print(f'  [{pool}] 新題體檢：{len(new_q)} 題、每題 {min(sizes)}～{max(sizes)} 盤（中位數 {int(np.median(sizes))}）、'
                  f'顏色 {ng.color.value_counts().to_dict()}（候選 {cc}）、題內黑白都有 {mix} 題、手數中位數 {int(ng.n_moves.median())}、'
                  f'擺子局 {int((ng.n_setup > 0).sum())}、HD {ng.hd.value_counts().head(4).to_dict()}、重播失敗 {int((ng.ok == 0).sum())}')
            if models and (args.whiten or args.xc_whiten) and sws is None and set(ng.color) - set(cc):
                print(f'  警告：[{pool}] 新題有候選沒有的顏色，候選池估計的 Sw 在跨色時接近亂猜，請加 --sw_ref')
            xq = ~is_old & np.array([not set(idx.color.values[g]) & set(cc) for g in qg])
            if xq.any():
                print(f'  [{pool}] 新題有 {int(xq.sum())} 題的棋局全是候選沒有的顏色：這些題的開局習慣改用不分顏色的詞')
        okv = idx.ok.to_numpy()
        q_bad = sum(int((~okv[g].astype(bool)).sum()) for g in qg)
        if q_bad:
            no_setup = (sub[sub.kind == 'query'].n_setup == 0).all()
            print(f'  警告：[{pool}] 題目有 {q_bad} 盤重播失敗，已排除' +
                  ('；題目都沒有 AB/AW 擺子，像是刪掉開局卻沒補擺子。候選用整盤時 v2 接近亂猜，'
                   '請照作業流程「刪掉開局卻沒補擺子時」讓候選也刪開局、跑第二次（不加 --sw_ref）' if no_setup else ''))
        cg = [[r for r in g if okv[r]] or g for g in cg]  # 重播失敗的盤 moves／states 全是 0，不拿來算分；整組都失敗才保留
        qg = [[r for r in g if okv[r]] or g for g in qg]
        # 跨色題的分數和整池題目一起算（IDF 與各組標準化含同色題）；試過只和候選一起算，假新題反而較差
        S_h = habit_scores(idx, moves, cg, qg, w)
        if xq.any():
            S_h = np.where(xq[:, None], habit_scores(idx, moves, cg, qg, w, strip=True), S_h)
        S_v = v2_scores(models, cg, qg, args.whiten, sws) if models else None
        if xq.any() and models and (args.xc_models or args.xc_whiten is not None):
            ids = [int(i) for i in args.xc_models.split(',')] if args.xc_models else list(range(len(models)))
            xa = args.whiten if args.xc_whiten is None else args.xc_whiten
            S_x = v2_scores([models[i] for i in ids], cg, qg, xa, None if sws is None else [sws[i] for i in ids])
            S_v = np.where(xq[:, None], S_x, S_v)
            print(f'  [{pool}] 跨色題的 v2 改用第 {ids} 個模型（從 0 起）、白化 α={xa}')
        top = np.zeros((len(qg), 5), int)
        for label, sel, a, mode in [('舊題', is_old, args.a_old, old_mode), ('新題', ~is_old, args.a_new, args.calib_new)]:
            if not sel.any():
                continue
            cols = old_c if label == '舊題' else (~hit if pool in new_cols else np.ones(len(cg), bool))
            assert cols.sum() >= 5, f'[{pool}] {label}可選的候選不到 5 位'
            S = zs(S_h[np.ix_(sel, cols)])
            if S_v is not None and a:
                S = S + a * zs(S_v[np.ix_(sel, cols)])
            assert np.isfinite(S).all(), f'[{pool}] {label}的分數有 NaN 或無限大，請檢查 v2 檔與白化設定'
            R, pmax = calibrate(S, mode, args.tau_new or args.tau if label == '新題' else args.tau, args.rho)
            report(f'[{pool}] {label}（a={a if S_v is not None else "無 v2"}）', S, R, pmax, mode)
            if label == '新題' and old_fp and (~hit).any():  # 候選有新加的人：看新題的答案是否集中在新候選
                t1 = np.flatnonzero(cols)[R.argmax(1)]
                print(f'  [{pool}] 新題第一名落在新候選的有 {int((~hit[t1]).sum())} / {len(t1)} 題（新候選 {int((~hit).sum())} 位）')
            top[sel] = np.flatnonzero(cols)[np.argsort(-R, axis=1)[:, :5]]
        for qi, q in enumerate(questions[pool]):
            out.append([q] + [cands[pool][j] for j in top[qi]])
    subm = pd.DataFrame(out, columns=['question_id'] + [f'top_{k}' for k in range(1, 6)])
    validate(subm, questions, cands)
    subm.to_csv(args.out, index=False)
    print('已寫出', args.out)


if __name__ == '__main__':
    main()
