#!/usr/bin/env bash
# 第九輪：情境指紋候選提交檔（不寫 submissions/，不上傳）。照第二十八版 b 的步驟 4～5，只在兩路 P1 之前加新成員（R3，k=1、γ 固定，LTR 與 T_k 固定）。
# 用法：bash experiments/round9/meta_fp_real.sh <標籤> <正式分數檔> <γ>
set -euo pipefail
TAG=$1; FORMAL=$2; G=$3
PY="python -I -X utf8"
O=runs/round6_1121/cline28/N24
GF=runs/groups_v28_N24.txt
REF=submissions/sub_1121_v28N24.csv
D=runs/round9_1122/meta_fp/real/$TAG
mkdir -p $D
cd .
LTR_THREADS=2 $PY experiments/round9/ltr_real_dump_add.py --zero 1 --groups $GF --tk 0.198,0.140,0.123,0.127 --ref $REF --feat $O/feat_N24.npz --add $FORMAL:$G:1 --out $D/zero_$TAG.csv > $D/dump_zero_$TAG.log 2>&1
LTR_THREADS=2 $PY experiments/round9/ltr_real_dump_add.py --model $O/ltr_own10_N24.npz --tk 0.196,0.140,0.123,0.127 --groups $GF --ref $REF --feat $O/feat_N24.npz --add $FORMAL:$G:1 --out $D/rr_$TAG.csv > $D/dump_rr_$TAG.log 2>&1
$PY experiments/round6/cline28_mix.py --zero $D/zero_$TAG.csv.npz --rr $D/rr_$TAG.csv.npz --ref $REF --out $D/sub_${TAG}_mix.csv > $D/mix_$TAG.log 2>&1
$PY experiments/round6/cline28_verify.py --zero $D/zero_$TAG.csv.npz --rr $D/rr_$TAG.csv.npz --mix $D/sub_${TAG}_mix.csv --base $D/zero_$TAG.csv --rrcsv $D/rr_$TAG.csv > $D/verify_$TAG.log 2>&1 || echo "verify 有未過的項目（看 $D/verify_$TAG.log）"
grep -h "加新成員" $D/dump_zero_$TAG.log
tail -1 $D/mix_$TAG.log
python -I -X utf8 - <<PYEOF
import pandas as pd, hashlib
a = pd.read_csv('$D/sub_${TAG}_mix.csv'); b = pd.read_csv('$O/sub_N24b_mix.csv')
assert list(a.question_id) == list(b.question_id)
for p in ['pub2', 'priv2']:
    m = a.question_id.str.startswith(p + '_q_')
    print(f'{p}：和第二十八版 b 比，第一名不同 {int((a[m].top_1.values != b[m].top_1.values).sum())} 題、前五名有任何不同 {int((a[m].iloc[:, 1:].values != b[m].iloc[:, 1:].values).any(1).sum())} 題')
print('SHA-256', hashlib.sha256(open('$D/sub_${TAG}_mix.csv', 'rb').read()).hexdigest())
PYEOF
