#!/bin/bash
# 定式習慣第二輪：組合 n3／p12／g10，另試 n2、n4 與權重。
cd .
PY="python"
date '+%F %T 開始'
declare -A V=( [n2]="--ngram 2" [n4]="--ngram 4" [n3pg]="--ngram 3 --plen 12 --gflen 10" [n4pg]="--ngram 4 --plen 12 --gflen 10" )
H="joseki/head_jsn3.npz"; CFG=()
for t in n2 n4 n3pg n4pg; do
  OMP_NUM_THREADS=4 "$PY" -I -X utf8 experiments/joseki_habits.py ${V[$t]} --tag $t 2>&1 | grep -v Warning | grep -E "all 單獨|jn 單獨" | tr '\n' ' '; echo " ($t)"
  H="$H,joseki/head_js$t.npz"
done
for t in n3 n2 n4 n3pg n4pg; do
  M="JS${t}jp,JS${t}jr,JS${t}jf,JS${t}gf,JS${t}jn"
  for g in 2 2.5 3; do CFG+=(--cfg "$t γ$g|JS:$g:$M"); done
done
for MODE in "--fine --seed 777" "--tk 0.273,0.193,0.169,0.169 --seed 4242" "--fine --seed 99"; do
  echo "== $MODE"
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 $MODE "${CFG[@]}" 2>&1 | grep -v Warning | grep "：自我測驗"
done
date '+%F %T 定式第二輪這一段結束'
