"""共用：把棋譜轉成 embedding、計算排名與比賽分數。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from cache import baseline_windows, player_move_positions, positions_by_color
from model_v2 import v2_windows

TOP_W = np.exp(-np.arange(5))  # 1, 0.368, 0.135, 0.050, 0.018


@torch.no_grad()
def embed_games(model, states, idx, rows, device, batch=4096, max_windows=None, seed=0,
                kind='baseline', moves=None, min_k=7):
    """回傳每盤棋的 embedding 總和 (len(rows), D) 與窗口數 (len(rows),)。
    max_windows: 每盤最多取幾個窗口（均勻抽樣，加快開發期評估）；None 代表全部（與官方一致）。
    kind: 'baseline'（官方 17 層）或 'v2'（需提供 moves）。min_k: 只用第 min_k 手以後的窗口。"""
    rng = np.random.default_rng(seed)
    pos_list, gid_list, col_list, k_list = [], [], [], []
    for j, r in enumerate(rows):
        row = idx.iloc[r]
        is_b = row['color'] == 'B'
        if moves is not None:
            pos = positions_by_color(moves, int(row['offset']), int(row['n_moves']), is_b, min_k=min_k)
        else:
            pos = player_move_positions(int(row['offset']), int(row['n_moves']), is_b, min_k=min_k)
        if max_windows is not None and len(pos) > max_windows:
            pos = np.sort(rng.choice(pos, max_windows, replace=False))
        pos_list.append(pos)
        gid_list.append(np.full(len(pos), j, np.int64))
        col_list.append(np.full(len(pos), is_b))
        k_list.append(pos - int(row['offset']))
    pos = np.concatenate(pos_list)
    gid = np.concatenate(gid_list)
    isb = np.concatenate(col_list)
    kk = np.concatenate(k_list)

    model.eval()
    sums = None
    counts = np.bincount(gid, minlength=len(rows)).astype(np.float64)
    for s in range(0, len(pos), batch):
        sl = slice(s, s + batch)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            if kind == 'baseline':
                x = torch.from_numpy(baseline_windows(states, pos[sl], isb[sl])).to(device)
                e = model(x.float()).float()
            else:
                x, pt = v2_windows(states, moves, pos[sl], isb[sl])
                e = model(torch.from_numpy(x).to(device).float(), torch.from_numpy(pt).to(device),
                          torch.from_numpy(kk[sl]).to(device)).float()
        if sums is None:
            sums = torch.zeros(len(rows), e.shape[1], device=device, dtype=torch.float64)
        sums.index_add_(0, torch.from_numpy(gid[s:s + batch]).to(device), e.double())
    return sums.cpu().numpy(), counts


EDGES = np.array([7, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 1 << 20])


@torch.no_grad()
def embed_games_buckets(model, states, idx, rows, device, moves, edges=EDGES, batch=4096):
    """v2 專用：每盤棋、每個手數區段的 embedding 總和 (len(rows), B, D) 與窗口數 (len(rows), B)。
    區段 b 涵蓋手數索引 edges[b] ≤ k < edges[b+1]；之後可在 CPU 上加總任意區段（例如題目從第 41 手起）。"""
    nb = len(edges) - 1
    off, nm, isb_all = idx.offset.values, idx.n_moves.values, (idx.color == 'B').values
    pos_list, gid_list = [], []
    for j, r in enumerate(rows):
        pos = positions_by_color(moves, int(off[r]), int(nm[r]), bool(isb_all[r]), min_k=int(edges[0]))
        pos_list.append(pos)
        gid_list.append(np.full(len(pos), j, np.int64))
    pos, gid = np.concatenate(pos_list), np.concatenate(gid_list)
    rows = np.asarray(rows)
    isb, kk = isb_all[rows[gid]], pos - off[rows[gid]].astype(np.int64)
    cell = gid * nb + np.searchsorted(edges, kk, side='right') - 1
    model.eval()
    sums = torch.zeros(len(rows) * nb, model.head[-1].out_features, device=device)
    for s in range(0, len(pos), batch):
        sl = slice(s, s + batch)
        x, pt = v2_windows(states, moves, pos[sl], isb[sl])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = model(torch.from_numpy(x).to(device).float(), torch.from_numpy(pt).to(device),
                      torch.from_numpy(kk[sl]).to(device)).float()
        sums.index_add_(0, torch.from_numpy(cell[sl]).to(device), e)
    counts = np.bincount(cell, minlength=len(rows) * nb).reshape(len(rows), nb)
    return sums.view(len(rows), nb, -1).cpu().numpy(), counts


def range_means(sums, counts, edges, k_from=7, k_to=None):
    """把分段總和加總成「第 k_from 到 k_to 手」的每盤平均向量；沒有窗口的盤回傳 ok=False。"""
    assert (k_from <= edges[0] or k_from in edges) and (k_to is None or k_to in edges), \
        f'手數範圍 {k_from}～{k_to} 必須落在分段邊界 {edges[:-1].tolist()} 上，否則實際範圍會被默默改掉'
    sel = np.flatnonzero((edges[:-1] >= k_from) & (edges[1:] <= (k_to if k_to is not None else edges[-1])))
    s = sum(sums[:, b].astype(np.float32) for b in sel)  # 逐段加總，避免一次展開整個陣列
    c = counts[:, sel].sum(1)
    return s / np.maximum(c, 1)[:, None], c > 0


def pool_mean(game_sums, game_counts, groups):
    """官方做法：把一組棋譜的所有窗口 embedding 直接平均（以窗口數加權）。groups: list of game-index lists。"""
    return np.stack([game_sums[g].sum(0) / max(game_counts[g].sum(), 1) for g in groups])


def rank_candidates(q, c, method='l2'):
    """回傳每題的候選排序（索引），method: l2（官方）、cos、center_cos。"""
    if method == 'l2':
        d = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        return np.argsort(d, axis=1)
    if method == 'center_cos':
        mu = c.mean(0, keepdims=True)
        q, c = q - mu, c - mu
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    cn = c / np.linalg.norm(c, axis=1, keepdims=True)
    return np.argsort(-(qn @ cn.T), axis=1)


def score(order, truth):
    """order: (Q, C) 排序；truth: (Q,) 正解候選索引。回傳比賽分數與 top-1 / top-5 命中率。"""
    top5 = order[:, :5]
    hit = top5 == truth[:, None]
    s = (hit * TOP_W[None, :]).sum(1)
    return float(s.mean()), float(hit[:, 0].mean()), float(hit.any(1).mean())
