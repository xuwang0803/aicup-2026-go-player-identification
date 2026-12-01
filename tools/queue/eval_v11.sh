#!/bin/bash
# 用法: bash eval_v11.sh <短名> <runs 底下的資料夾> <加進哪一組：sg 或 E17> [起手-止手]
# 和 eval_v10.sh 相同，只是基準換成第十一版（第十版＋sgE17M8：向量加進第四版基準、分類頭加進開局組）：
#   1. 第四版基準加 sgE17M8 與新模型（selftest_add.py --habit_indep --save_base，存的是兩個都加進去的分數）
#   2. 自我測驗的分類頭（selftest_head.py --save_heads）
#   3. 第十一版情境的比較（selftest_v9add.py --base 第四版＋sgE17M8 --pre "sg=sgM8;E17=sgE17M8"）
cd .
S=$1
F=$2
G=$3
RG=${4:-}
PY="python"
until [ -f runs/win/$F.npz ] && ! ps -ef | grep -v grep | grep -q "embed_windows.py $F "; do sleep 30; done
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/selftest_add.py "sgE17M8=v2_sgE17M8_s28:7-40" "$S=$F${RG:+:$RG}" --draws 3 --habit_indep --save_base runs/base_v4i_v11_${S}_S.npz > runs/exp_add11_${S}_i.txt 2>&1
echo "add exit=$?"
if [ -n "$RG" ]; then HM="$S=$F:$RG"; JOIN="$G=$S"; SEP="$S"; else HM="$S=$F,${S}C=$F:100-"; JOIN="$G=$S;C6=${S}C"; SEP="$S,${S}C"; fi
"$PY" -I -X utf8 experiments/selftest_head.py --models "$HM" --save_heads runs/heads_${S}.npz > runs/exp_head_${S}.txt 2>&1
echo "head exit=$?"
"$PY" -I -X utf8 experiments/selftest_v9add.py --heads runs/heads_sgM8.npz,runs/heads_sgE17M8.npz,runs/heads_${S}.npz --pre "sg=sgM8;E17=sgE17M8" --base runs/base_v4i_sgE17M8_S.npz --base_new runs/base_v4i_v11_${S}_S.npz --join "$JOIN" --sep "$SEP" > runs/exp_v11add_${S}.txt 2>&1
echo "v11add exit=$?"
sed -n '/每池 600 題/,$p' runs/exp_add11_${S}_i.txt
cat runs/exp_v11add_${S}.txt
