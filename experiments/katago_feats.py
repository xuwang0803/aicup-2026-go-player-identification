"""用 KataGo 人類落子模型（b18c384nbt-humanv0，官方 Q1 允許的開源預訓練模型）幫新題測試集的每盤棋算「段位似然」：
目標玩家每一手、在每個段位設定（humanSLProfile）下，實際落子的機率取 log，依手數段（預設 <40、40～99、≥100）加總。
另外記錄實際落子在該設定下的名次（是否第一、是否前三、名次總和）與 log 機率平方和。KataGo 全程在本機執行，不上傳任何資料。
輸出 npz：rows（快取列號）、profiles、edges、logp／cnt／top1／logp2／top3／rnk（盤數 × 設定數 × 段數）。
用法: python -I experiments/katago_feats.py --out runs/kg/feats.npz [--profiles rank_15k,rank_5k,rank_1d,rank_5d,rank_9d]
      [--pools public,private] [--kinds cand,query] [--limit 0] [--side self|opp] [--edges 40,100]
"""
import argparse
import bisect
import json
import math
import subprocess
import sys
import threading
import time

sys.path.insert(0, 'src')
import numpy as np

from cache import load_cache

KG = 'tools/katago/opencl/katago.exe'
CFG = 'tools/katago/cfg/human_analysis.cfg'
MODEL = 'tools/katago/models/b18c384nbt-humanv0.bin.gz'
COLS = 'ABCDEFGHJKLMNOPQRST'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--profiles', default='rank_15k,rank_5k,rank_1d,rank_5d,rank_9d')
    ap.add_argument('--pools', default='public,private')
    ap.add_argument('--kinds', default='cand,query')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--side', default='self', choices=['self', 'opp'])  # opp：改算對手那一邊的著手（對手段位）
    ap.add_argument('--edges', default='40,100')  # 手數段的分界（第幾手起算下一段）
    args = ap.parse_args()
    profs = args.profiles.split(',')
    edges = [int(x) for x in args.edges.split(',')]
    idx, _, moves = load_cache('data/cache/tests_1111')
    sel = idx[idx.pool.isin(args.pools.split(',')) & idx.kind.isin(args.kinds.split(','))]
    rows = sel.index.to_numpy()[:args.limit or None]
    n, P, NP = len(rows), len(profs), len(edges) + 1
    # logp2：log 機率平方和；top3：實際落子在前三名；rnk：實際落子的名次（0 起算，最多記到 20）總和
    logp, cnt, top1, logp2, top3, rnk = (np.zeros((n, P, NP)) for _ in range(6))
    queries, want, nturn = [], 0, {}
    for gi, r in enumerate(rows):
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        m = moves[off:off + nm].astype(np.int64)
        isw = m >= 361
        pt = m % 361
        row_, col_ = pt // 19, pt % 19  # 快取用 sgfmill 座標：第 0 列在最下面
        mv = [['W' if w else 'B', f'{COLS[c]}{rr + 1}'] for w, rr, c in zip(isw, row_, col_)]
        target_w = (idx.color.values[r] == 'W') != (args.side == 'opp')
        turns = [t for t in range(nm) if isw[t] == target_w]
        nturn[gi] = len(turns)
        komi = 0.5 if int(idx.hd.values[r]) == 1 else 6.5  # 讓先不貼目、和棋白勝
        for pi, prof in enumerate(profs):
            queries.append(json.dumps({'id': f'{gi}|{pi}', 'moves': mv, 'rules': 'japanese', 'komi': komi,
                                       'boardXSize': 19, 'boardYSize': 19, 'analyzeTurns': turns, 'maxVisits': 1,
                                       'includePolicy': True, 'overrideSettings': {'humanSLProfile': prof}}))
            want += len(turns)
    # 每盤每一手實際落點在 policy 裡的位置（policy 從左上 A19 開始逐列往下）
    actual = {}
    for gi, r in enumerate(rows):
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        pt = moves[off:off + nm].astype(np.int64) % 361
        actual[gi] = (18 - pt // 19) * 19 + pt % 19
    print(f'{n:,} 盤 × {P} 個段位設定，共 {want:,} 個局面', flush=True)

    err = open(args.out + '.katago.txt', 'w', encoding='utf-8')  # KataGo 的訊息寫檔，不接管線（接管線不讀會卡住）
    p = subprocess.Popen([KG, 'analysis', '-config', CFG, '-model', MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, encoding='utf-8', bufsize=1)
    gate = threading.Semaphore(256)  # 同時送進去的查詢最多 256 個，避免 KataGo 一次排太多
    left = {}

    def writer():
        for q in queries:
            gate.acquire()
            p.stdin.write(q + '\n')
            p.stdin.flush()

    threading.Thread(target=writer, daemon=True).start()
    got, t0, last = 0, time.time(), time.time()
    while got < want:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('KataGo 提早結束')
        res = json.loads(line)
        if 'error' in res:
            raise RuntimeError(f'KataGo 錯誤：{res}')
        if 'warning' in res:
            continue
        gi, pi = map(int, res['id'].split('|'))
        t = res['turnNumber']
        pol = res['policy']
        a = actual[gi][t]
        ph = bisect.bisect_right(edges, t)
        pa = pol[a]
        lp = math.log(max(pa, 1e-6))
        rk = sum(1 for v in pol if v > pa)
        logp[gi, pi, ph] += lp
        logp2[gi, pi, ph] += lp * lp
        cnt[gi, pi, ph] += 1
        top1[gi, pi, ph] += float(rk == 0)
        top3[gi, pi, ph] += float(rk < 3)
        rnk[gi, pi, ph] += min(rk, 20)
        got += 1
        key = (gi, pi)
        left[key] = left.get(key, nturn[gi]) - 1
        if left[key] == 0:
            gate.release()
        if time.time() - last > 60:
            el = time.time() - t0
            print(f'  {got:,}/{want:,} 個局面，{got / el:.0f} 個／秒，預估剩 {(want - got) / max(got / el, 1e-9) / 60:.0f} 分', flush=True)
            last = time.time()
    p.stdin.close()
    p.wait(timeout=120)
    np.savez(args.out, rows=rows, profiles=np.array(profs), edges=np.array(edges), logp=logp, cnt=cnt, top1=top1, logp2=logp2, top3=top3, rnk=rnk)
    print(f'完成：{want:,} 個局面，耗時 {(time.time() - t0) / 60:.1f} 分；已存到 {args.out}', flush=True)


if __name__ == '__main__':
    main()
