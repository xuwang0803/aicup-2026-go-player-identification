#!/bin/bash
# 第四批訓練資料：同一批 7,613 位玩家（含已在第三批 A 的 val_v1 保留玩家，所以加 --include_held）再多抽，
# 剩餘至少 8 盤的玩家每人最多 48 盤（11/16 03:30 估約 2,890 位、125,895 盤）。等 stage_more8.sh 全部結束才開始。
# 分 4 段（kg_trunk_train.py --skip／--limit，挑法每段相同），每段各自存 meta.npz：重跑時已抽完的段跳過，做到一半的段刪掉重抽。
cd .
PY="python"
R=runs
until grep -q "一萬五千步對照結束" runs/stage_more8.log 2>/dev/null; do sleep 60; done
MF=$R/kgtrain_p3000g8s1_res/meta.npz,$R/kgtrain_p4000g8s1_res/meta.npz,$R/kgtrain_more16s1_res/meta.npz,$R/kgtrain_more40s1_res/meta.npz,$R/kgtrain_new48s1_res/meta.npz,$R/kgtrain_more72s1_res/meta.npz,$R/kgtrain_more72r_res/meta.npz
S=31474
date '+%F %T 第四批開始'
for C in 0 1 2 3; do
  D=$R/kgtrain_more120c${C}_res
  if [ -f $D/meta.npz ]; then echo "第四批第 $C 段已抽完，跳過"; continue; fi
  rm -rf $D
  date "+%F %T 第四批第 $C 段開始"
  "$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $D --players 7000 --games 48 --min_more 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 17 \
    --include_held --skip $((C * S)) --limit $S --more_from $MF > runs/kgtrain_more120c${C}_res.log 2>&1
  echo "第 $C 段 exit=$? $(date '+%T')"; grep -v Warning runs/kgtrain_more120c${C}_res.log | grep "同一批\|跳過\|完成："
  [ -f $D/meta.npz ] || { echo "第 $C 段沒有 meta.npz，停止"; exit 1; }
done
"$PY" -I -X utf8 -c "
import numpy as np
R = 'runs/'
old = set()
for d in ['p3000g8s1', 'p4000g8s1', 'more16s1', 'more40s1', 'new48s1', 'more72s1', 'more72r']:
    with np.load(R + f'kgtrain_{d}_res/meta.npz', allow_pickle=True) as m:
        old |= set(np.unique(m['row']).tolist())
parts, nbad = [], 0
for c in range(4):
    with np.load(R + f'kgtrain_more120c{c}_res/meta.npz', allow_pickle=True) as m:
        parts.append(np.unique(m['row']))
        nbad += len(m['bad_rows'])
allr = np.concatenate(parts)
print(f'第四批：四段 {[len(p) for p in parts]} 盤（無法重播 {nbad} 盤），合計 {len(allr):,} 盤；段與段重疊 {len(allr) - len(np.unique(allr))}；和舊資料重疊 {len(set(allr.tolist()) & old)}；各段依序 {all(parts[i].max() < parts[i + 1].min() for i in range(3))}')
assert len(allr) == len(np.unique(allr)) and not set(allr.tolist()) & old and all(parts[i].max() < parts[i + 1].min() for i in range(3))
" || { echo "第四批核對沒過，停止"; exit 1; }
date '+%F %T 第四批結束'
