#!/bin/bash
# KataGo 主幹中間層（第 6、12 個殘差塊之後，程式裡叫 block5、block11）：抽 → 每池標準化 → mlpc256 分類頭與每盤 PLDA → 疊到第十五版比較。
cd .
PY="python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/kg_trunk_layers.py --layers trunk_after_block5,trunk_after_block11 --out_prefix runs/win/kg_r1d --profile rank_1d --workers 12 --mem 0.35 > runs/kg_r1d_layers.log 2>&1
echo "layers exit=$?"
for L in b5 b11; do
  "$PY" -I -X utf8 experiments/kg_win_norm.py runs/win/kg_r1d_$L.npz > runs/kg_r1d_${L}_norm.log 2>&1
  echo "norm $L exit=$?"
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_${L}_z.npz --name kgL${L#b} --out runs/heads_kgL${L#b}.npz > runs/exp_head_kgL${L#b}.txt 2>&1
  echo "head $L exit=$?"
  "$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kg_r1d_$L.npz runs/kgx_B_gamefeat_$L.npz > runs/kgx_B_gamefeat_$L.log 2>&1
  "$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_$L.npz --mode all --pca 0 --alpha 0.3 --name kgPL${L#b} --out runs/kgx_B_plda_$L.npz > runs/kgx_B_plda_$L.log 2>&1
  echo "plda $L exit=$?"
done
R=runs
H=$R/heads_sgM8.npz,$R/heads_sgE17M8.npz,$R/heads_sgM4.npz,$R/heads_kgZL.npz,$R/heads_sgE17M8b.npz,$R/kgx_A_heads_kgA_mlpc256.npz,$R/kgx_A_heads_kgA_mlpc256_s1.npz,$R/kgx_B_plda.npz,$R/heads_kgL5.npz,$R/heads_kgL11.npz,$R/kgx_B_plda_b5.npz,$R/kgx_B_plda_b11.npz
"$PY" -I -X utf8 experiments/selftest_v9add.py --heads $H --pre "sg=sgM8;E17=sgE17M8,sgE17M8b" --pre_new "短段@2=sgM8,sgM4;KG@6=kgA_mlpc256,kgA_mlpc256_s1;PB@3=kgB_plda" --base $R/base_v4i_v11_sgE17M8b_S.npz --join "KG=kgL5;KG=kgL11;PB=kgPL5;PB=kgPL11" --sep "kgL5,kgL11,kgPL5,kgPL11" --gammas "1,2,3,4" > runs/exp_v15add_layers.txt 2>&1
echo "v15add exit=$?"
grep -v Warning runs/kg_r1d_layers.log | tail -n 3
grep -h "單獨（24" runs/exp_head_kgL5.txt runs/exp_head_kgL11.txt
grep -h "單獨\|alone" runs/kgx_B_plda_b5.log runs/kgx_B_plda_b11.log | tail -n 4
cat runs/exp_v15add_layers.txt
