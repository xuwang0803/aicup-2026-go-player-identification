"""棋譜快取：把每盤棋「每一手下之前的盤面」壓縮存檔，訓練與推論時直接讀取。

格式（out_dir 內）:
  states.u8   uint8 memmap, 形狀 (總手數, 2, 46)：第 0 層黑子、第 1 層白子，各 361 格 bitpack 成 46 bytes
  moves.i16   int16 memmap, 形狀 (總手數,)：row*19+col，白棋再加 361（row 採 sgfmill 慣例，0 在最下方）
  index.csv   每盤一列：原始欄位 + hd, n_moves, offset, ok
盤面方向與官方 utils.SGFParsePlayerIdentification 相同（sgfmill 座標）。
"""
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sgfmill import boards

MOVE_RE = re.compile(r';([BW])\[([a-s]{2})\]')
HD_RE = re.compile(r'HD\[(\d+)\]')
SETUP_RE = re.compile(r'A([BW])((?:\s*\[[a-s]{2}(?::[a-s]{2})?\])+)')  # 值之間可有空白；[aa:cc] 是 FF[4] 的矩形簡寫
NB = 46  # ceil(361 / 8)

_STATES = None
_MOVES = None


def replay_game(sgf):
    """重播一盤棋。回傳 (packed[n,2,46], moves[n], ok, alternating)。ok=False 代表有不合法著手（官方會跳過該局）。"""
    mv = MOVE_RE.findall(sgf)
    n = len(mv)
    board = boards.Board(19)
    grid = board.board
    black = np.zeros((19, 19), np.bool_)
    white = np.zeros((19, 19), np.bool_)
    first = MOVE_RE.search(sgf)
    span = lambda p, q: map(chr, range(min(ord(p), ord(q)), max(ord(p), ord(q)) + 1))
    for c, pts in SETUP_RE.findall(sgf[:first.start()] if first else sgf):  # 擺子（AB/AW），訓練集沒有，測試集若有就先擺上
        for a, b in re.findall(r'\[([a-s]{2})(?::([a-s]{2}))?\]', pts):
            for xy in [x + y for x in span(a[0], (b or a)[0]) for y in span(a[1], (b or a)[1])]:
                row, col = 18 - (ord(xy[1]) - 97), ord(xy[0]) - 97
                if grid[row][col] is None:
                    board.play(row, col, 'b' if c == 'B' else 'w')
                    (black if c == 'B' else white)[row, col] = True
    if black.any() or white.any():  # 擺子裡沒有氣的棋塊會被 sgfmill 提掉，numpy 盤面跟著同步
        arr = np.array(grid, dtype=object)
        black[:] = arr == 'b'
        white[:] = arr == 'w'
    states = np.zeros((n, 2, 19, 19), np.bool_)
    moves = np.zeros(n, np.int16)
    alternating = True
    for i, (c, xy) in enumerate(mv):
        states[i, 0] = black
        states[i, 1] = white
        col = ord(xy[0]) - 97
        row = 18 - (ord(xy[1]) - 97)
        is_b = c == 'B'
        if is_b != (i % 2 == 0):
            alternating = False
        try:
            board.play(row, col, 'b' if is_b else 'w')
        except ValueError:
            return None, None, False, alternating
        moves[i] = row * 19 + col + (0 if is_b else 361)
        (black if is_b else white)[row, col] = True
        for r1, c1 in ((row, col), (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= r1 < 19 and 0 <= c1 < 19 and grid[r1][c1] is None and (black[r1, c1] or white[r1, c1]):
                arr = np.array(grid, dtype=object)
                black[:] = arr == 'b'
                white[:] = arr == 'w'
                break
    arr = np.array(grid, dtype=object)
    assert (black == (arr == 'b')).all() and (white == (arr == 'w')).all(), 'numpy 盤面與 sgfmill 不一致'
    packed = np.packbits(states.reshape(n, 2, 361), axis=-1)
    return packed, moves, True, alternating


def _init_worker(out_dir, total):
    global _STATES, _MOVES
    _STATES = np.memmap(os.path.join(out_dir, 'states.u8'), np.uint8, 'r+', shape=(total, 2, NB))
    _MOVES = np.memmap(os.path.join(out_dir, 'moves.i16'), np.int16, 'r+', shape=(total,))


def _work(task):
    rows, sgfs, offsets = task
    out = []
    for r, s, off in zip(rows, sgfs, offsets):
        packed, moves, ok, alt = replay_game(s)
        if ok:
            n = len(moves)
            _STATES[off:off + n] = packed
            _MOVES[off:off + n] = moves
        out.append((r, ok, alt))
    _STATES.flush()
    _MOVES.flush()
    return out


def build_cache(df, out_dir, nproc=14, chunk=2000):
    """df 至少要有 sgf_content、color 欄位；其他欄位原樣存進 index.csv。"""
    os.makedirs(out_dir, exist_ok=False)
    df = df.reset_index(drop=True).copy()
    df['hd'] = df.sgf_content.str.extract(HD_RE)[0].fillna(0).astype(int)
    df['n_setup'] = df.sgf_content.str.count(r'A[BW]\s*\[')
    df['n_pass'] = df.sgf_content.str.count(r';[BW]\[(?:tt)?\]')
    df['n_moves'] = df.sgf_content.str.count(MOVE_RE.pattern)
    df['offset'] = np.concatenate([[0], np.cumsum(df.n_moves.values)[:-1]]).astype(np.int64)
    total = int(df.n_moves.sum())
    np.memmap(os.path.join(out_dir, 'states.u8'), np.uint8, 'w+', shape=(total, 2, NB)).flush()
    np.memmap(os.path.join(out_dir, 'moves.i16'), np.int16, 'w+', shape=(total,)).flush()
    print(f'{len(df):,} 盤, 共 {total:,} 手, states 檔 {total * 2 * NB / 1e9:.1f} GB', flush=True)

    sgfs = df.sgf_content.tolist()
    offs = df.offset.tolist()
    tasks = [(list(range(i, min(i + chunk, len(df)))), sgfs[i:i + chunk], offs[i:i + chunk])
             for i in range(0, len(df), chunk)]
    ok = np.zeros(len(df), np.int8)
    alt = np.zeros(len(df), np.int8)
    t0 = time.time()
    with Pool(nproc, initializer=_init_worker, initargs=(out_dir, total)) as pool:
        for j, res in enumerate(pool.imap_unordered(_work, tasks)):
            for r, o, a in res:
                ok[r] = o
                alt[r] = a
            if (j + 1) % 50 == 0 or j + 1 == len(tasks):
                el = time.time() - t0
                print(f'  {j + 1}/{len(tasks)} 批, {el / 60:.1f} 分, 預估剩 {el / (j + 1) * (len(tasks) - j - 1) / 60:.1f} 分', flush=True)
    df['ok'] = ok
    df['alternating'] = alt
    df.drop(columns=['sgf_content']).to_csv(os.path.join(out_dir, 'index.csv'), index=False)
    print(f'完成: 不合法棋譜 {int((ok == 0).sum())} 盤, 非黑白交替 {int(((alt == 0) & (ok == 1)).sum())} 盤, '
          f'總耗時 {(time.time() - t0) / 60:.1f} 分', flush=True)
    return df


def load_cache(cache_dir):
    idx = pd.read_csv(os.path.join(cache_dir, 'index.csv'))
    total = int(idx.n_moves.sum())
    states = np.memmap(os.path.join(cache_dir, 'states.u8'), np.uint8, 'r', shape=(total, 2, NB))
    moves = np.memmap(os.path.join(cache_dir, 'moves.i16'), np.int16, 'r', shape=(total,))
    return idx, states, moves


def baseline_windows(states, g, is_black):
    """官方 17 層特徵：g 為該手在 states 中的全域位置（需 >= 該局 offset+7）。
    回傳 (B,17,19,19) uint8：8 層自己（舊到新）、8 層對手、1 層執色。"""
    idx = g[:, None] + np.arange(-7, 1)[None, :]
    bits = np.unpackbits(states[idx], axis=-1, count=361).reshape(len(g), 8, 2, 19, 19)
    b = is_black[:, None, None, None]
    own = np.where(b, bits[:, :, 0], bits[:, :, 1])
    opp = np.where(b, bits[:, :, 1], bits[:, :, 0])
    col = np.broadcast_to(is_black[:, None, None, None].astype(np.uint8), (len(g), 1, 19, 19))
    return np.concatenate([own, opp, col], axis=1)


def player_move_positions(offset, n_moves, is_black, min_k=7):
    """回傳某盤棋中「目標玩家」所有可用窗口的全域位置（k >= min_k 且輪到該玩家）。假設黑白交替、黑先（訓練集已驗證）。"""
    start = min_k if (min_k % 2 == 0) == bool(is_black) else min_k + 1
    return offset + np.arange(start, n_moves, 2, dtype=np.int64)


def positions_by_color(moves, offset, n_moves, is_black, min_k=7):
    """同上，但依每手實際的顏色挑選（測試集若不是黑白交替也正確）。"""
    k = np.arange(min_k, n_moves, dtype=np.int64)
    is_w = moves[offset + min_k:offset + n_moves] >= 361
    return offset + k[is_w != bool(is_black)]


RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def main_train(train_dir, out_dir, nproc):
    frames = [pd.read_csv(os.path.join(train_dir, f'train_{r}.csv')) for r in RANKS]
    df = pd.concat(frames, ignore_index=True)
    build_cache(df, out_dir, nproc=nproc)


if __name__ == '__main__':
    # python -I src/cache.py train <training_dir> <out_dir> [nproc]
    if sys.argv[1] == 'train':
        main_train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 14)
