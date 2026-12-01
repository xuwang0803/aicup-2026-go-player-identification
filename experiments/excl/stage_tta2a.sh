#!/bin/bash
# 8 方向平均第 2 段之一：全部 14,200 盤補抽其餘 6 個方向（g=2～7），兩個方向一組共用 CPU 建好的輸入、各組各自存檔，
# 中斷後只損失當下那一組（kg_trunk_resid_sym.py 會跳過 sym_stats.json 裡已有、各層檔也都在的方向）。
# 第 1 段（g=1）的判定：兩方向換掉 +0.0009／−0.0001／+0.0008（4／6 ×3），三種子平均 ≥ +0.0005 且至少 4／6（runs/tta_full/exp_tta1.txt）。
set -e
cd .
PY="python"
for P in 2,3 4,5 6,7; do
  date "+%F %T 抽方向 $P 開始"
  "$PY" -I -X utf8 experiments/kg_trunk_resid_sym.py --syms $P --out runs/tta_full --workers 4
done
date '+%F %T 第 2 段抽取結束'
