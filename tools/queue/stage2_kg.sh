#!/bin/bash
# KataGo 內部特徵第 2 關：抽全部新題棋局的主幹特徵 → 候選分類頭自我測驗 → 疊到第十二版比較。
#   kgT＝第 7 手以後全部、kgTE＝第 7～40 手（開局組）、kgTC＝第 100 手以後（C6 組）
cd .
PY="python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/kg_trunk.py --out runs/win/kg_r1d.npz --profile rank_1d --workers 6 > runs/kg_r1d_trunk.log 2>&1
echo "trunk exit=$?"
"$PY" -I -X utf8 experiments/selftest_head.py --models "kgT=kg_r1d,kgTE=kg_r1d:7-40,kgTC=kg_r1d:100-" --save_heads runs/heads_kgT.npz > runs/exp_head_kgT.txt 2>&1
echo "head exit=$?"
"$PY" -I -X utf8 experiments/selftest_v9add.py --heads runs/heads_sgM8.npz,runs/heads_sgE17M8.npz,runs/heads_sgM4.npz,runs/heads_kgT.npz --pre "sg=sgM8;E17=sgE17M8" --pre_new "短段@2=sgM8,sgM4" --base runs/base_v4i_sgE17M8_S.npz --join "sg=kgT;E17=kgTE;C6=kgTC" --sep "kgT,kgTE,kgTC" > runs/exp_v12add_kgT.txt 2>&1
echo "v12add exit=$?"
tail -n 3 runs/kg_r1d_trunk.log
grep -E "單獨 s1500|s1500 γ2" runs/exp_head_kgT.txt
cat runs/exp_v12add_kgT.txt
