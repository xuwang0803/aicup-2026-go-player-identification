"""角落定式習慣（對稱正規化）：現有開局習慣（src/habits2.py）的詞都用原始座標，同一個定式下在不同角會變成不同的詞。
這裡把每個角（9×9，不含中線）的落子轉到左上角、再用「第一手不在對角線上的那手要在上三角」做轉置正規化，產生幾組詞：
  jp：角落前 2～8 手的順序（S＝目標玩家、O＝對手、相對座標）；
  jr：對手在角上下一手後，玩家在同一角的下一手（局部應手）；
  jt：對手在角上下一手後，玩家下一手不在這個角（脫先），記對手那手的相對座標；
  jf：每個角是誰先進、第一手在哪；
  gf：全盤前 2～6 手（雙方）在 8 種對稱下取最小表示的佈局（不分方位）。
只看全盤前 120 手。每組用 habits2.group_sims（indep＝True：IDF 與標準化只用候選估，每題分數不受同池其他題目影響）算 (題, 候選) 相似度；
自我測驗用和其他成分相同的分割（selftest_v6add.splits），存成 v24_add.py 讀得到的頭檔（鍵「名稱|1500|池|抽樣|k」），另存五組平均 JSall。
只輸出統計量，不印棋譜。
參數（預設值就是第一版）：--maxt 只看前幾手、--cs 角落邊長、--plen 角落順序最長幾手、--gflen 佈局最長幾手、
--ngram 角落裡任意位置連續 n 手（0＝不做，另成 jn 組）、--colorp 1＝詞加上目標玩家執色、--tag 輸出檔名後綴。
用法: python -I -X utf8 experiments/joseki_habits.py [--maxt 120] [--cs 9] [--plen 8] [--gflen 6] [--ngram 0] [--colorp 0] [--tag ""] [--real]
--real：真實題目對全部候選（每池 600 位各 10 盤），每組存 runs/head/JS<tag><組>.npz（格式同其他正式檔，題目與候選順序照 runs/comp_real_v21.npz）。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import scipy.sparse as sp

from cache import load_cache
from habits2 import group_sims
from selftest_v6add import splits

R = 'runs/'
ap = argparse.ArgumentParser()
for a, v in [('--maxt', 120), ('--cs', 9), ('--plen', 8), ('--gflen', 6), ('--ngram', 0), ('--colorp', 0)]:
    ap.add_argument(a, type=int, default=v)
ap.add_argument('--tag', default='')
ap.add_argument('--real', action='store_true')  # 正式版：真實題目對全部候選，存到 runs/head/
ARGS = ap.parse_args()
GRP = ['jp', 'jr', 'jt', 'jf', 'gf'] + (['jn'] if ARGS.ngram else [])
MAXT = ARGS.maxt
CS = ARGS.cs
SYM = [lambda r, c: (r, c), lambda r, c: (c, 18 - r), lambda r, c: (18 - r, 18 - c), lambda r, c: (18 - c, r),
       lambda r, c: (c, r), lambda r, c: (18 - r, c), lambda r, c: (18 - c, 18 - r), lambda r, c: (r, 18 - c)]


def corner_of(r, c):
    if CS <= 9:
        if (r >= CS and r <= 18 - CS) or (c >= CS and c <= 18 - CS):
            return None
        return (r > 9) * 2 + (c > 9)
    if r == 9 or c == 9:
        return None
    return (r > 9) * 2 + (c > 9)


def tokens(m_raw, is_black):
    m = m_raw[:MAXT]
    pos, white = m % 361, m >= 361
    me = white != is_black  # 目標玩家下的手
    rc = [divmod(int(x), 19) for x in pos]
    seqs = {q: [] for q in range(4)}  # 每個角：(第幾手, 誰, r', c')
    for t, (r, c) in enumerate(rc):
        q = corner_of(r, c)
        if q is None:
            continue
        rr, cc = (r if r < 9 else 18 - r), (c if c < 9 else 18 - c)
        seqs[q].append((t, 'S' if me[t] else 'O', rr, cc))
    out = {g: [] for g in GRP}
    for q, s in seqs.items():
        if not s:
            continue
        tr = next(((r > c) for _, _, r, c in s if r != c), False)
        s = [(t, w, c, r) if tr else (t, w, r, c) for t, w, r, c in s]
        lab = [f'{w}{r}{c}' for _, w, r, c in s]
        out['jf'].append('F' + lab[0])
        if ARGS.ngram:
            for j in range(len(lab) - ARGS.ngram + 1):
                out['jn'].append('N' + ','.join(lab[j:j + ARGS.ngram]))
        for j in range(2, min(len(s), ARGS.plen) + 1):
            out['jp'].append('P' + ','.join(lab[:j]))
        for a, b in zip(s[:-1], s[1:]):
            if a[1] == 'O' and b[1] == 'S':
                out['jr'].append(f'R{a[2]}{a[3]}>{b[2]}{b[3]}')
        for t, w, r, c in s:
            if w == 'O' and t + 1 < len(rc) and me[t + 1] and corner_of(*rc[t + 1]) != q:
                out['jt'].append(f'T{r}{c}')
    first = rc[:ARGS.gflen]
    for L in range(2, len(first) + 1):
        reps = []
        for f in SYM:
            reps.append(','.join(f'{"S" if me[t] else "O"}{f(r, c)[0]}.{f(r, c)[1]}' for t, (r, c) in enumerate(first[:L])))
        out['gf'].append(f'G{L}_' + min(reps))
    if ARGS.colorp:
        cp = 'b' if is_black else 'w'
        out = {g: [cp + t for t in v] for g, v in out.items()}
    return out


def main():
    t0 = time.time()
    idx, _, moves = load_cache('data/cache/tests_1111')
    vocab = {g: {} for g in GRP}
    trip = {g: ([], []) for g in GRP}
    off, nm, colr = idx.offset.to_numpy(), idx.n_moves.to_numpy(), idx.color.to_numpy(dtype=str)
    for gi in range(len(idx)):
        m_raw = moves[int(off[gi]):int(off[gi]) + int(nm[gi])].astype(np.int64)
        for g, toks in tokens(m_raw, colr[gi] == 'B').items():
            for tok in toks:
                trip[g][0].append(gi)
                trip[g][1].append(vocab[g].setdefault(tok, len(vocab[g])))
    mats = {}
    for g in GRP:
        X = sp.csr_matrix((np.ones(len(trip[g][0])), trip[g]), shape=(len(idx), len(vocab[g])))
        X.sum_duplicates()
        mats[g] = X
        print(f'{g}：詞彙 {len(vocab[g]):,}，每盤平均 {X.sum() / len(idx):.1f} 個詞', flush=True)
    if ARGS.real:
        # 正式版：每池 600 位候選全部 10 盤對 400 題，題目與候選順序照 runs/comp_real_v21.npz；每組存一個 runs/head/JS<tag><組>.npz
        comp = np.load(R + 'comp_real_v21.npz', allow_pickle=False)
        keys = idx.key.to_numpy(dtype=str)
        res = {g: {} for g in GRP}
        for pool in ['public', 'private']:
            qk, ckey = list(comp[f'questions_{pool}']), list(comp[f'cands_{pool}'])
            pm = idx.pool.to_numpy(dtype=str) == pool
            cg = [np.flatnonzero(pm & (keys == c)) for c in ckey]
            qg = [np.flatnonzero(pm & (keys == q)) for q in qk]
            assert all(len(g) == 10 for g in cg) and all(len(g) in (1, 2, 3, 5) for g in qg)
            assert (idx.kind.to_numpy(dtype=str)[np.concatenate(cg)] == 'cand').all() and (idx.kind.to_numpy(dtype=str)[np.concatenate(qg)] == 'query').all()
            sims = group_sims(mats, cg, qg, indep=True)
            for g in GRP:
                res[g][f'S_{pool}'] = sims[g].astype(np.float32)
                res[g][f'q_{pool}'] = np.array(qk)
                res[g][f'c_{pool}'] = np.array(ckey)
        cfg = ' '.join(f'{a}={getattr(ARGS, a)}' for a in ['maxt', 'cs', 'plen', 'gflen', 'ngram', 'colorp'])
        for g in GRP:
            np.savez(R + f'head/JS{ARGS.tag}{g}.npz', feat=np.array('experiments/joseki_habits.py'), cfg=np.array(f'{g} {cfg}'), **res[g])
            print(f'已存 runs/head/JS{ARGS.tag}{g}.npz', flush=True)
        return
    out = {}
    for (p, d, k), (cg, qg) in splits(idx, 3).items():
        sims = group_sims(mats, cg, qg, indep=True)
        allz = 0
        for g in GRP:
            S = sims[g]
            out[f'JS{ARGS.tag}{g}|1500|{p}|{d}|{k}'] = S.astype(np.float32)
            allz = allz + S
        out[f'JS{ARGS.tag}all|1500|{p}|{d}|{k}'] = (allz / len(GRP)).astype(np.float32)
    os.makedirs(R + 'joseki', exist_ok=True)
    np.savez(R + f'joseki/head_js{ARGS.tag}.npz', **out)

    def solo(name):
        v = []
        for key in out:
            if key.startswith(name + '|'):
                S = out[key]
                r = (S > np.diag(S)[:, None]).sum(1)
                v.append((key.split('|')[-1], np.where(r < 5, np.exp(-r.astype(float)), 0).mean()))
        ks = {kk: np.mean([x for kk2, x in v if kk2 == kk]) for kk in ['1', '2', '3', '5']}
        return np.mean([x for _, x in v]), ks

    for g in GRP + ['all']:
        s, ks = solo('JS' + ARGS.tag + g)
        print(f'JS{ARGS.tag}{g} 單獨 {s:.4f}（每題 1／2／3／5 盤 ' + '／'.join(f'{ks[x]:.4f}' for x in ['1', '2', '3', '5']) + f'）', flush=True)
    print(f'完成（{time.time() - t0:.0f} 秒）')


if __name__ == '__main__':
    main()
