#!/bin/bash
# 第二十六版 h：合併版（研究結論_1117_凌晨 3.1）。第二十六版 f 的分組加上 NBNN 組「2:NBLN5T8,NBLN20T8」，
# 分群互斥改用 BP 重排 P1（溫度倍數 0.7、兩群 λ 0.5、60 次、阻尼 0.5、容許 1e-3）。其他組、權重、z 都沿用第二十六版 f。
# 只在新種子驗收依判法 B 通過後才跑（實驗紀錄 11/17 03:10 的事先登記）。
# 用法：bash experiments/levers_1117/stage_v26h.sh <bund5k：1＝PB 組 5 級 6 個成員換成八方向版 kgTSKT8*，0＝不換> <T_k：bundle_validate_Dp.txt 印出的「合併版」T_k，逗號分隔>
set -e
cd .
PY="python"
B5=$1
TK=$2
[ -n "$TK" ] && { [ "$B5" = 0 ] || [ "$B5" = 1 ]; } || { echo "用法：bash experiments/levers_1117/stage_v26h.sh <0 或 1> <T_k>"; exit 1; }
for f in NBLN5T8 NBLN20T8; do [ -f runs/head/$f.npz ] || { echo "缺 runs/head/$f.npz"; exit 1; }; done
date '+%F %T 第二十六版 h 開始（bund5k '"$B5"'、T_k '"$TK"'）'
G=$(cat runs/groups_v26f.txt)
if [ "$B5" = 1 ]; then
  T=runs/tta_r5k
  H=runs/head
  prod() {  # 和 stage_v26g.sh 相同；頭檔已經存在就跳過
    for W in 3 10; do
      [ -f $H/$3w$W.npz ] || OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_prod_tr.py --feat $1 --layer $2 --train runs/kgx_B_trainfeat_r5k_res_s1.npz --alpha 0.3 --w $W --out $H/$3w$W.npz > $H/$3w$W.log 2>&1
    done
  }
  prod $T/gamefeat_r5kT8_trunkfinal.npz trunkfinal kgTSKT8F &
  prod $T/gamefeat_r5kT8_b5.npz trunk_after_block5 kgTSKT85 &
  prod $T/gamefeat_r5kT8_b11.npz trunk_after_block11 kgTSKT811 &
  wait
  for f in kgTSKT8Fw3 kgTSKT85w3 kgTSKT811w3 kgTSKT8Fw10 kgTSKT85w10 kgTSKT811w10; do [ -f runs/head/$f.npz ] || { echo "缺 runs/head/$f.npz"; exit 1; }; done
  G=$(echo "$G" | sed -E "s/kgTSK(F|5|11)w/kgTSKT8\1w/g")
fi
G="$G;2:NBLN5T8,NBLN20T8"
echo "$G" > runs/groups_v26h.txt
"$PY" -I -X utf8 experiments/variant_real.py --name v26h --groups "$G" --z 0.3125 --bp 0.7,0.5,60 --tk $TK --excl_groups "2,3,5|1,3" --out submissions/sub_1117_v26h.csv > runs/build_v26h.log 2>&1
"$PY" -I -X utf8 experiments/excl/verify_fusion.py --groups "$G" --z 0.3125 --tk $TK --bp 0.7,0.5,60 --sub submissions/sub_1117_v26h.csv --ref submissions/sub_1116_v26f.csv > runs/verify_v26h.log 2>&1
mkdir -p submissions/upload_1117_v26h
cp submissions/sub_1117_v26h.csv submissions/upload_1117_v26h/submission_player.csv
md5sum submissions/sub_1117_v26h.csv
sha256sum submissions/upload_1117_v26h/submission_player.csv
wc -c -l submissions/upload_1117_v26h/submission_player.csv
tail -n 4 runs/build_v26h.log
tail -n 4 runs/verify_v26h.log
date '+%F %T 第二十六版 h 結束'
