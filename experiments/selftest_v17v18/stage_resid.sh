#!/bin/bash
# 選擇殘差（實際落點特徵 − 策略加權期望特徵）：等訓練棋局抽完 → 抽三層殘差 → 每池標準化 → mlpc256 分類頭與 PLDA → 疊到第十六版比較。
cd .
PY="python"
S=experiments/selftest_v17v18
until [ -f runs/kgtrain_p3000g8/meta.npz ]; do sleep 30; done
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/kg_trunk_resid.py --layers trunk_after_block5,trunk_after_block11,trunkfinal --out_prefix runs/win/kg_r1d_res --workers 12 --mem 0.3 > runs/kg_r1d_res.log 2>&1
echo "resid exit=$?"
for L in b5 b11 trunkfinal; do
  N=${L/trunkfinal/F}; N=${N#b}
  "$PY" -I -X utf8 experiments/kg_win_norm.py runs/win/kg_r1d_res_$L.npz > runs/kg_r1d_res_${L}_norm.log 2>&1
  echo "norm $L exit=$?"
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_${L}_z.npz --name kgR$N --out runs/heads_kgR$N.npz --mem 0.25 > runs/exp_head_kgR$N.txt 2>&1
  echo "head $L exit=$?"
  "$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kg_r1d_res_$L.npz runs/kgx_B_gamefeat_res_$L.npz > runs/kgx_B_gamefeat_res_$L.log 2>&1
  "$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_res_$L.npz --mode all --pca 0 --alpha 0.3 --name kgRP$N --out runs/kgx_B_plda_res_$L.npz > runs/kgx_B_plda_res_$L.log 2>&1
  echo "plda $L exit=$?"
done
"$PY" -I -X utf8 $S/v16_add.py --heads heads_kgR5.npz,heads_kgR11.npz,heads_kgRF.npz,kgx_B_plda_res_b5.npz,kgx_B_plda_res_b11.npz,kgx_B_plda_res_trunkfinal.npz --join "KG=kgRF;KG=kgR5,kgR11,kgRF;PB=kgRPF;PB=kgRP5,kgRP11,kgRPF" --sep "kgRF,kgRPF,kgR11,kgRP11" --gammas "1,2,3,4" > runs/exp_v16add_resid.txt 2>&1
echo "v16add exit=$?"
grep -v Warning runs/kg_r1d_res.log | tail -n 1
grep -h "單獨（24" runs/exp_head_kgR5.txt runs/exp_head_kgR11.txt runs/exp_head_kgRF.txt
grep -h "單獨" runs/kgx_B_plda_res_b5.log runs/kgx_B_plda_res_b11.log runs/kgx_B_plda_res_trunkfinal.log | cut -c1-120
cat runs/exp_v16add_resid.txt
