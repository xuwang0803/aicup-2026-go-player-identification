"""開局落點習慣與個人定式庫（原始座標，不做對稱轉換；experiments/selftest_habit.py、selftest_book.py 的正式版）。
習慣表：目標玩家第 j 手（同顏色）落點的分布＝該候選的次數，往全池同一手的分布平滑（強度 beta）。
定式庫：題目第 j 手之前的整串著手（含雙方）若在某位候選的盤裡出現過，改用該候選在這串之後的應手次數，往習慣表平滑（強度 beta2）。
分數＝Σ_j weights[j] × 習慣表的 log 機率 ＋ lam × Σ_{j<book_j} 定式庫的修正量。統計只用傳進來的候選盤（呼叫端每池分開，官方 Q10）。
"""
import numpy as np


def _first_moves(idx, moves, rows, J, states=None):
    """states 給了就用「盤面＋執色」當定式庫的鍵（不同著手順序走到同一盤面也算同一個），否則用之前的整串著手。"""
    isw = idx.color.values == 'W'
    first, keys = {}, {}
    for r in rows:
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        m = moves[off:off + min(nm, 2 * J + 2)]
        plies = np.nonzero((m >= 361) == isw[r])[0][:J]
        f = np.full(J, -1, np.int64)
        f[:len(plies)] = m[plies].astype(np.int64) % 361
        first[r] = f
        if states is None:
            k = [m[:i].tobytes() if i > 0 else None for i in plies]  # 黑棋第 1 手之前是空的，不進定式庫
        else:
            k = [states[off + i].tobytes() + bytes([int(isw[r])]) if i > 0 else None for i in plies]
        keys[r] = k + [None] * (J - len(plies))
    return first, keys


def opening_scores(idx, moves, cg, qg, weights=(1.0, 0.5, 0.25), beta=1.0, book_j=3, beta2=1.0, lam=1.0, states=None):
    """cg／qg：每位候選、每題的快取列號清單。states：快取的盤面（給了就用盤面當定式庫的鍵）。回傳 (題數, 候選數)。"""
    J = max(len(weights), book_j)
    isw = idx.color.values == 'W'
    first, keys = _first_moves(idx, moves, sorted({r for g in list(cg) + list(qg) for r in g}), J, states)
    enroll = [r for g in cg for r in g]
    T = {}
    for j in range(J):
        for c in (False, True):
            e = [first[r][j] for r in enroll if isw[r] == c and first[r][j] >= 0]
            pop = (np.bincount(e, minlength=361) + 0.5) / (len(e) + 0.5 * 361)
            cnt = np.zeros((len(cg), 361))
            for i, g in enumerate(cg):
                for r in g:
                    if isw[r] == c and first[r][j] >= 0:
                        cnt[i, first[r][j]] += 1
            T[j, c] = np.log((cnt + beta * pop[None, :]) / (cnt.sum(1, keepdims=True) + beta))
    lib = {}
    for i, g in enumerate(cg):
        for r in g:
            for j in range(book_j):
                if keys[r][j] is not None:
                    lib.setdefault(keys[r][j], {}).setdefault(i, []).append(first[r][j])
    S = np.zeros((len(qg), len(cg)))
    for qi, g in enumerate(qg):
        for r in g:
            for j in range(J):
                x = first[r][j]
                if x < 0:
                    continue
                if j < len(weights):
                    S[qi] += weights[j] * T[j, isw[r]][:, x]
                if j < book_j and keys[r][j] in lib:
                    for i, mv in lib[keys[r][j]].items():
                        ph = np.exp(T[j, isw[r]][i, x])
                        S[qi, i] += lam * (np.log((mv.count(x) + beta2 * ph) / (len(mv) + beta2)) - np.log(ph))
    return S
