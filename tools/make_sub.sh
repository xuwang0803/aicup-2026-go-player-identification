#!/bin/bash
# 產生提交檔：第五版的完整設定（9 個 v2 模型、PLDA held+pool、讓先、對手、13 個候選分類頭），後面可以再加 predict2.py 的參數。
# 用法: bash tools/make_sub.sh <輸出 csv> [其他 predict2 參數，例如 --open_g 2]
# 不加參數時應和 submissions/sub_1112_v5.csv 逐位元相同（MD5 1e8b857c1f29b024fcfeb1b8fc4264b8）。
cd .
R=runs
H=$R/head
M="v2_pc36k v2_sg36k v2_sg_s12 v2_sg_s11 v2_sg_s13 v2_sg_s14 v2_sgM32_s20 v2_sgE17_s22 v2_sg_s15"
V=$(for m in $M; do printf "%s/%s/final_b_tests1111.npz," $R $m; done)
HO=$(for m in $M; do printf "%s/%s/final_b_heldout.npz," $R $m; done)
V=${V%,}
HO=${HO%,}
HG="3@$H/E17.npz;4@$H/sg.npz,$H/sg12.npz,$H/sg11.npz,$H/sg13.npz,$H/sg14.npz,$H/sg15.npz;2@$H/sgC.npz,$H/sg12C.npz,$H/sg11C.npz,$H/sg13C.npz,$H/sg14C.npz,$H/sg15C.npz"
OUT=$1
shift
"python" -I -X utf8 src/predict2.py --tests data/tests_1111/tests --cache_out data/cache/tests_1111 \
  --v2 $V --heldout $HO --k_to 0,0,0,0,0,0,0,40,0 --stats held+pool --held_max 40 --hd_b 1.5 \
  --opp $R/v2_sg36k/final_b_tests1111_opp.npz,$R/v2_sg_s12/final_b_tests1111_opp.npz --opp_c 0.5 --head_groups "$HG" \
  --old_csv runs/reg_final5.csv --out "$OUT" --a 6 --a_by_k 1:4,2:6,3:8,5:12 --calib none --norm 每題 --habit 無色 "$@"
