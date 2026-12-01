#!/bin/bash
# 第十七版之後的選擇殘差延伸（顯示卡兩條線並行，最後疊到第十七版比較，比較用 scratchpad/v17_add.py）：
#  線一：三顆殘差分類頭換種子 1（kgR5s1、kgR11s1、kgRFs1）；第 12 層殘差試三種練法（每段 512 窗口、隱藏層 1024、6000 步）
#  線二：rank_1d 第 3、9、15 層（trunk_after_block2／8／14）的殘差 → 每池標準化 → 分類頭 kgR2／kgR8／kgR14 與 PLDA kgRP2／kgRP8／kgRP14
cd .
PY="python"
S=experiments/selftest_v17v18
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
lane1() {
  for L in b5 b11 trunkfinal; do
    N=${L/trunkfinal/F}; N=${N#b}
    "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_${L}_z.npz --name kgR${N}s1 --out runs/heads_kgR${N}s1.npz --seed 1 --mem 0.25 > runs/exp_head_kgR${N}s1.txt 2>&1
    echo "線一 種子1 $L exit=$?"
  done
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_b11_z.npz --name kgR11M512 --out runs/heads_kgR11M512.npz --M 512 --mem 0.25 > runs/exp_head_kgR11M512.txt 2>&1
  echo "線一 M512 exit=$?"
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_b11_z.npz --name kgR11h1024 --out runs/heads_kgR11h1024.npz --hid 1024 --mem 0.25 > runs/exp_head_kgR11h1024.txt 2>&1
  echo "線一 h1024 exit=$?"
  "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_b11_z.npz --name kgR11st6k --out runs/heads_kgR11st6k.npz --steps 6000 --mem 0.25 > runs/exp_head_kgR11st6k.txt 2>&1
  echo "線一 6000 步 exit=$?"
}
lane2() {
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I -X utf8 experiments/kg_trunk_resid.py --layers trunk_after_block2,trunk_after_block8,trunk_after_block14 --out_prefix runs/win/kg_r1d_res --workers 12 --mem 0.3 > runs/kg_r1d_res_b2b8b14.log 2>&1
  echo "線二 殘差抽取 exit=$?"
  for L in b2 b8 b14; do
    N=${L#b}
    "$PY" -I -X utf8 experiments/kg_win_norm.py runs/win/kg_r1d_res_$L.npz > runs/kg_r1d_res_${L}_norm.log 2>&1
    "$PY" -I -X utf8 experiments/kg_mlpc_selftest.py --win runs/win/kg_r1d_res_${L}_z.npz --name kgR$N --out runs/heads_kgR$N.npz --mem 0.25 > runs/exp_head_kgR$N.txt 2>&1
    echo "線二 分類頭 $L exit=$?"
    "$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kg_r1d_res_$L.npz runs/kgx_B_gamefeat_res_$L.npz > runs/kgx_B_gamefeat_res_$L.log 2>&1
    "$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_res_$L.npz --mode all --pca 0 --alpha 0.3 --name kgRP$N --out runs/kgx_B_plda_res_$L.npz > runs/kgx_B_plda_res_$L.log 2>&1
    echo "線二 PLDA $L exit=$?"
  done
}
lane1 &
lane2 &
wait
H="heads_kgR5s1.npz,heads_kgR11s1.npz,heads_kgRFs1.npz,heads_kgR11M512.npz,heads_kgR11h1024.npz,heads_kgR11st6k.npz,heads_kgR2.npz,heads_kgR8.npz,heads_kgR14.npz,kgx_B_plda_res_b2.npz,kgx_B_plda_res_b8.npz,kgx_B_plda_res_b14.npz"
KG17="kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11"
PB17="kgRPF,kgRP5,kgRP11"
"$PY" -I -X utf8 $S/v17_add.py --heads $H \
  --cfg "殘差分類頭加種子 1|KG:8:$KG17,kgRFs1,kgR5s1,kgR11s1" \
  --cfg "殘差分類頭加種子 1、γ10|KG:10:$KG17,kgRFs1,kgR5s1,kgR11s1" \
  --cfg "kgR11 換成每段 512 窗口|KG:8:kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11M512" \
  --cfg "kgR11 換成隱藏層 1024|KG:8:kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11h1024" \
  --cfg "kgR11 換成 6000 步|KG:8:kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11st6k" \
  --cfg "KG 組加第 3、9、15 層殘差|KG:8:$KG17,kgR2,kgR8,kgR14" \
  --cfg "KG 組加第 9、15 層殘差|KG:8:$KG17,kgR8,kgR14" \
  --cfg "KG 組加第 3、9、15 層殘差、γ10|KG:10:$KG17,kgR2,kgR8,kgR14" \
  --cfg "PB 組加第 3、9、15 層殘差|PB:11:$PB17,kgRP2,kgRP8,kgRP14" \
  --cfg "PB 組加第 9、15 層殘差|PB:11:$PB17,kgRP8,kgRP14" \
  --cfg "PB 組加第 3、9、15 層殘差、γ13|PB:13:$PB17,kgRP2,kgRP8,kgRP14" \
  --cfg "兩組都加第 3、9、15 層|KG:8:$KG17,kgR2,kgR8,kgR14;PB:11:$PB17,kgRP2,kgRP8,kgRP14" \
  --cfg "新層另一組 γ2|新L:2:kgR2,kgR8,kgR14,kgRP2,kgRP8,kgRP14" \
  --cfg "新層另一組 γ4|新L:4:kgR2,kgR8,kgR14,kgRP2,kgRP8,kgRP14" > runs/exp_v17add_round4.txt 2>&1
echo "比較 exit=$?"
grep -h "單獨（24" runs/exp_head_kgR5s1.txt runs/exp_head_kgR11s1.txt runs/exp_head_kgRFs1.txt runs/exp_head_kgR11M512.txt runs/exp_head_kgR11h1024.txt runs/exp_head_kgR11st6k.txt runs/exp_head_kgR2.txt runs/exp_head_kgR8.txt runs/exp_head_kgR14.txt
grep -h "單獨" runs/kgx_B_plda_res_b2.log runs/kgx_B_plda_res_b8.log runs/kgx_B_plda_res_b14.log | cut -c1-200
grep -v Warning runs/exp_v17add_round4.txt
echo "這一輪的顯示卡實驗結束"
