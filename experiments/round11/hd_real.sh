#!/usr/bin/env bash
# 第十一輪：E0 β2＋HD 候選提交檔（不寫 submissions/，不上傳）。複製自 experiments/round10_dir/M/e0_real.sh，E0 固定 β2，另加 --hdbeta。
# 以下是原檔說明：第十輪：E0 候選提交檔。照 experiments/round9/meta_fp_real.sh 的 O1 γ12 步驟，
# 兩路都先加 O1 γ12 的 Δ（正式成員 formal_mfpO1.npz、γ12、只加 k=1），再在 P1 之前扣 β·0.7·T_k·E0（全部 k）。
# HD β=0 時整條流程應和 E0 β2 上傳檔逐位元相同（SHA-256 a04752da…6083）。
# 用法：bash experiments/round11/hd_real.sh <標籤> <HD β>
set -euo pipefail
TAG=$1; BETA=$2
PY="python -I -X utf8"
O=runs/round6_1121/cline28/N24
GF=runs/groups_v28_N24.txt
REF=submissions/sub_1121_v28N24.csv
FORMAL=runs/round9_1122/meta_fp/formal_mfpO1.npz
O1=runs/round9_1122/meta_fp/real/O1g12
D=runs/round11_1124/hd/real/$TAG
E0REF=runs/round10_1123/dir/M/real/b2/sub_b2_mix.csv
mkdir -p $D
cd .
LTR_THREADS=2 $PY experiments/round11/ltr_real_dump_hd.py --zero 1 --groups $GF --tk 0.198,0.140,0.123,0.127 --ref $REF --feat $O/feat_N24.npz --add $FORMAL:12:1 --e0beta 2 --hdbeta $BETA --out $D/zero_$TAG.csv > $D/dump_zero_$TAG.log 2>&1
LTR_THREADS=2 $PY experiments/round11/ltr_real_dump_hd.py --model $O/ltr_own10_N24.npz --tk 0.196,0.140,0.123,0.127 --groups $GF --ref $REF --feat $O/feat_N24.npz --add $FORMAL:12:1 --e0beta 2 --hdbeta $BETA --out $D/rr_$TAG.csv > $D/dump_rr_$TAG.log 2>&1
$PY experiments/round6/cline28_mix.py --zero $D/zero_$TAG.csv.npz --rr $D/rr_$TAG.csv.npz --ref $REF --out $D/sub_${TAG}_mix.csv > $D/mix_$TAG.log 2>&1
$PY experiments/round6/cline28_verify.py --zero $D/zero_$TAG.csv.npz --rr $D/rr_$TAG.csv.npz --mix $D/sub_${TAG}_mix.csv --base $D/zero_$TAG.csv --rrcsv $D/rr_$TAG.csv > $D/verify_$TAG.log 2>&1 || echo "verify 有未過的項目（看 $D/verify_$TAG.log）"
grep -h "加新成員\|E0 β\|HD β" $D/dump_zero_$TAG.log $D/dump_rr_$TAG.log || true
tail -1 $D/mix_$TAG.log
python -I -X utf8 - <<PYEOF
import pandas as pd, hashlib
a = pd.read_csv('$D/sub_${TAG}_mix.csv'); b = pd.read_csv('$E0REF')
assert list(a.question_id) == list(b.question_id)
for p in ['pub2', 'priv2']:
    m = a.question_id.str.startswith(p + '_q_')
    print(f'{p}：和 E0 β2 比，第一名不同 {int((a[m].top_1.values != b[m].top_1.values).sum())} 題、前五名有任何不同 {int((a[m].iloc[:, 1:].values != b[m].iloc[:, 1:].values).any(1).sum())} 題')
m = ~a.question_id.str.startswith(('pub2_q_', 'priv2_q_'))
print(f'舊題 {int(m.sum())} 列和 E0 β2 相同：{a[m].equals(b[m])}')
print('SHA-256', hashlib.sha256(open('$D/sub_${TAG}_mix.csv', 'rb').read()).hexdigest())
print('E0 β2 原檔 SHA-256', hashlib.sha256(open('$E0REF', 'rb').read()).hexdigest())
PYEOF
