#!/bin/bash
# 段位設定改成 5 級（rank_5k）的選擇殘差：「一般人的預期」換成 5 級棋手的預期。三層（第 6、12 層與最後一層）→ 每池標準化 →
# 分類頭 kgK5／kgK11／kgKF、PLDA alpha 0.3（kgKP5…）與 alpha 3（kgKP5a3…）→ 疊到第十八版 b 比較（experiments/selftest_v17v18/v18b_add.py）。
cd .
PY="python"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I -X utf8 experiments/kg_trunk_resid.py --profile rank_5k --layers trunk_after_block5,trunk_after_block11,trunkfinal --out_prefix runs/win/kg_r5k_res --workers 12 --mem 0.3 > runs/kg_r5k_res.log 2>&1
echo "5 級殘差抽取 exit=$?"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
H=""
for L in b5 b11 trunkfinal; do
  N=${L/trunkfinal/F}; N=${N#b}
  "$PY" -I -X utf8 experiments/kg_win_norm.py runs/win/kg_r5k_res_$L.npz > runs/kg_r5k_res_${L}_norm.log 2>&1
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r5k_res_${L}_z.npz --name kgK$N --out runs/heads_kgK$N.npz --mem 0.25 > runs/exp_head_kgK$N.txt 2>&1
  echo "分類頭 kgK$N exit=$?"
  "$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kg_r5k_res_$L.npz runs/kgx_B_gamefeat_r5k_$L.npz > runs/kgx_B_gamefeat_r5k_$L.log 2>&1
  "$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_r5k_$L.npz --mode all --pca 0 --alpha 0.3 --name kgKP$N --out runs/kgx_B_plda_r5k_$L.npz > runs/kgx_B_plda_r5k_$L.log 2>&1
  "$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_r5k_$L.npz --mode all --pca 0 --alpha 3.0 --name kgKP${N}a3 --out runs/kgx_B_plda_r5k_${L}_a3.npz > runs/kgx_B_plda_r5k_${L}_a3.log 2>&1
  echo "PLDA kgKP$N exit=$?"
  H="$H,heads_kgK$N.npz,kgx_B_plda_r5k_$L.npz,kgx_B_plda_r5k_${L}_a3.npz"
done
H=${H#,}
KH="kgK5,kgK11,kgKF"
KP="kgKP5,kgKP11,kgKPF,kgKP5a3,kgKP11a3,kgKPFa3"
KG="kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11"
PB="kgRPF,kgRP5,kgRP11,kgRPFa3,kgRP5a3,kgRP11a3,kgRP8,kgRP14,kgRP8a3,kgRP14a3"
"$PY" -I -X utf8 experiments/selftest_v17v18/v18b_add.py --heads $H \
  --cfg "5 級殘差分類頭另一組 γ1|新KH:1:$KH" --cfg "5 級殘差分類頭另一組 γ2|新KH:2:$KH" --cfg "5 級殘差分類頭另一組 γ4|新KH:4:$KH" \
  --cfg "5 級殘差 PLDA 另一組 γ2|新KP:2:$KP" --cfg "5 級殘差 PLDA 另一組 γ4|新KP:4:$KP" --cfg "5 級殘差 PLDA 另一組 γ6|新KP:6:$KP" \
  --cfg "5 級殘差分類頭加進 KG 組|KG:8:$KG,$KH" --cfg "5 級殘差分類頭加進 KG 組 γ10|KG:10:$KG,$KH" \
  --cfg "5 級殘差 PLDA 加進 PB 組|PB:16:$PB,$KP" --cfg "5 級殘差 PLDA 加進 PB 組 γ20|PB:20:$PB,$KP" > runs/exp_v18badd_r5k.txt 2>&1
echo "比較 exit=$?"
grep -v Warning runs/kg_r5k_res.log | tail -n 1
grep -h "單獨（24" runs/exp_head_kgK5.txt runs/exp_head_kgK11.txt runs/exp_head_kgKF.txt
grep -h "單獨" runs/kgx_B_plda_r5k_*.log | sed -E 's/（C:[^，]*，//; s/；24 個.*//'
grep -v Warning runs/exp_v18badd_r5k.txt
echo "5 級殘差這一段結束"
