"""測試 KataGo 人類落子模型：送一盤自己編的開局（不是比賽資料），比較兩個段位設定下「實際落子」的機率，並量速度。
用法: python -I experiments/katago_probe.py
"""
import json
import math
import subprocess
import time

KG = 'tools/katago/opencl/katago.exe'
CFG = 'tools/katago/cfg/human_analysis.cfg'
MODEL = 'tools/katago/models/b18c384nbt-humanv0.bin.gz'
COLS = 'ABCDEFGHJKLMNOPQRST'
MOVES = ['Q16', 'D4', 'Q3', 'D16', 'R5', 'C14', 'F17', 'O17', 'C6', 'F3', 'R14', 'R10', 'C10', 'K4', 'K16', 'P4']


def idx_of(gtp):
    col = COLS.index(gtp[0])
    row = int(gtp[1:])  # GTP 第 1 列在最下面；policy 從左上 A19 開始、逐列往下
    return (19 - row) * 19 + col


def main():
    # stderr 一定要寫進檔案：接成管線卻不讀的話，第一次調校的大量訊息會塞滿管線，KataGo 就卡住不動
    err = open('tools/katago/logs/probe_stderr.txt', 'w', encoding='utf-8')
    p = subprocess.Popen([KG, 'analysis', '-config', CFG, '-model', MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, encoding='utf-8', bufsize=1)
    moves = [['B' if i % 2 == 0 else 'W', m] for i, m in enumerate(MOVES)]
    profiles = ['rank_15k', 'rank_5k', 'rank_1d', 'rank_5d', 'rank_9d']
    t0 = time.time()
    for prof in profiles:
        q = {'id': prof, 'moves': moves, 'rules': 'japanese', 'komi': 6.5, 'boardXSize': 19, 'boardYSize': 19,
             'analyzeTurns': list(range(len(moves))), 'maxVisits': 1, 'includePolicy': True,
             'overrideSettings': {'humanSLProfile': prof}}
        p.stdin.write(json.dumps(q) + '\n')
    p.stdin.flush()
    got = {}
    while sum(len(v) for v in got.values()) < len(profiles) * len(moves):
        line = p.stdout.readline()
        if not line:
            print('KataGo 結束了，訊息在 tools/katago/logs/probe_stderr.txt')
            return
        r = json.loads(line)
        if 'error' in r:
            print('錯誤：', r)
            return
        if 'warning' in r:
            print('警告：', r)
            continue
        got.setdefault(r['id'], {})[r['turnNumber']] = r
    el = time.time() - t0
    first = got[profiles[0]][0]
    print('回傳欄位：', sorted(first.keys()))
    for prof in profiles:
        lp = [math.log(max(got[prof][t]['policy'][idx_of(MOVES[t])], 1e-9)) for t in range(len(MOVES))]
        hp = ''
        if 'humanPolicy' in got[prof][0]:
            hlp = [math.log(max(got[prof][t]['humanPolicy'][idx_of(MOVES[t])], 1e-9)) for t in range(len(MOVES))]
            hp = f'，humanPolicy 平均 log P {sum(hlp) / len(hlp):.3f}'
        print(f'{prof}：policy 平均 log P {sum(lp) / len(lp):.3f}{hp}')
    print(f'{len(profiles) * len(moves)} 個局面，耗時 {el:.1f} 秒（含第一次調校與載入）')
    p.stdin.close()
    p.wait(timeout=60)


if __name__ == '__main__':
    main()
