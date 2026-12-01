#!/bin/bash
# 用法: bash eval_v10.sh <短名> <runs 底下的資料夾> <加進哪一組：sg 或 E17> [起手-止手]
# 等新模型的每手向量（runs/win/<資料夾>.npz）算完，自動跑：
#   1. 每題獨立的第四版基準加新模型（selftest_add.py --habit_indep --save_base）
#   2. 自我測驗的分類頭（selftest_head.py --save_heads；sg 類是整盤一顆加第 100 手以後一顆，給了手數範圍就只有那一顆）
#   3. 第十版情境的比較（selftest_v9add.py --pre "sg=sgM8"）
cd .
S=$1
F=$2
G=$3
RG=${4:-}
PY="python"
until [ -f runs/win/$F.npz ] && ! ps -ef | grep -v grep | grep -q "embed_windows.py $F "; do sleep 30; done
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/selftest_add.py "$S=$F${RG:+:$RG}" --draws 3 --habit_indep --save_base runs/base_v4i_${S}_S.npz > runs/exp_add_${S}_i.txt 2>&1
echo "add exit=$?"
if [ -n "$RG" ]; then HM="$S=$F:$RG"; JOIN="$G=$S"; SEP="$S"; else HM="$S=$F,${S}C=$F:100-"; JOIN="$G=$S;C6=${S}C"; SEP="$S,${S}C"; fi
"$PY" -I -X utf8 experiments/selftest_head.py --models "$HM" --save_heads runs/heads_${S}.npz > runs/exp_head_${S}.txt 2>&1
echo "head exit=$?"
"$PY" -I -X utf8 experiments/selftest_v9add.py --heads runs/heads_sgM8.npz,runs/heads_${S}.npz --pre "sg=sgM8" --base_new runs/base_v4i_${S}_S.npz --join "$JOIN" --sep "$SEP" > runs/exp_v10add_${S}.txt 2>&1
echo "v10add exit=$?"
sed -n '/每池 600 題/,$p' runs/exp_add_${S}_i.txt
cat runs/exp_v10add_${S}.txt
