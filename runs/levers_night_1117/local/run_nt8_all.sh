#!/bin/bash
# NBNN（8 方向平均、32 維；raw／LN5／LN20／LN50／vote 一次算）補齊兩池 × 3 抽樣 × k=1,2,3,5，每次只跑一個（池, 抽樣），每支約 4 分。
cd .
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="python"
for P in public private; do for D in 0 1 2; do
  timeout 700 "$PY" -I -X utf8 runs/levers_night_1117/local/nb3.py --pool $P --draws $D --ks 1,2,3,5 --dim 32 --dirs 0,1,2,3,4,5,6,7 --name NT8 --out runs/levers_night_1117/local/nb/NT8_$P.npz 2>&1 | grep -v Warning
done; done
date '+%F %T 全部完成'
