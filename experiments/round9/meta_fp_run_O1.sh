#!/usr/bin/env bash
# 第九輪：對手側抽完 → O1（本人 40＋對手 40 等權）特徵、擬真成員檔、接回第二十八版 b 比較（登記見實驗紀錄 01:5x）
set -uo pipefail
PY="python -I -X utf8"
D=runs/round9_1122/meta_fp
cd .
until [ -s runs/round9_1122/meta_fp/full_opp/feat.npz ]; do sleep 60; done
sleep 20
$PY experiments/round9/meta_fp_combine.py --self $D/full/feat.npz,$D/full_query/feat.npz --opp $D/full_opp/feat.npz --w_self 0.5 --out $D/feat_O1.npz || exit 1
$PY experiments/round9/meta_fp_member.py --feat $D/feat_O1.npz --out $D/mfpO1.npz --name mfpO1 --std 1 --alpha 0.01 --cols 0,1,2,3,4,5,6,7,8 | tail -1 || exit 1
$PY experiments/round9/meta_fp_cline28.py --member $D/mfpO1.npz:mfpO1 --gammas 8 --refit 0 > $D/ga_O1.txt 2>&1
grep -h "合計" -A1 $D/ga_O1.txt | tail -1
grep -h "^GA" $D/ga_O1.txt
