#!/bin/bash
# 用法: bash eval_v12.sh <短名> <runs 底下的資料夾> <加進哪幾組，用 + 連接：sg、E17、短段> [起手-止手]
# 和 eval_v11.sh 相同，只是最後一步的基準換成第十二版（第十一版＋短段組 [sgM8, sgM4] 權重 2；向量和第十一版相同）：
#   1. 第四版基準加 sgE17M8 與新模型（selftest_add.py --habit_indep --save_base，存的是兩個都加進去的分數）
#   2. 自我測驗的分類頭（selftest_head.py --save_heads）
#   3. 第十二版情境的比較（selftest_v9add.py --pre "sg=sgM8;E17=sgE17M8" --pre_new "短段@2=sgM8,sgM4"）
#   例：每段 8 手的新模型用 "sg+短段"，會分別試加進 sg 組、加進短段組，以及全部一起加。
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
JOIN=""
for g in ${G//+/ }; do JOIN="$JOIN$g=$S;"; done
if [ -n "$RG" ]; then HM="$S=$F:$RG"; SEP="$S"; else HM="$S=$F,${S}C=$F:100-"; JOIN="${JOIN}C6=${S}C"; SEP="$S,${S}C"; fi
"$PY" -I -X utf8 experiments/selftest_head.py --models "$HM" --save_heads runs/heads_${S}.npz > runs/exp_head_${S}.txt 2>&1
echo "head exit=$?"
"$PY" -I -X utf8 experiments/selftest_v9add.py --heads runs/heads_sgM8.npz,runs/heads_sgE17M8.npz,runs/heads_sgM4.npz,runs/heads_${S}.npz --pre "sg=sgM8;E17=sgE17M8" --pre_new "短段@2=sgM8,sgM4" --base runs/base_v4i_sgE17M8_S.npz --base_new runs/base_v4i_v11_${S}_S.npz --join "$JOIN" --sep "$SEP" > runs/exp_v12add_${S}.txt 2>&1
echo "v12add exit=$?"
sed -n '/每池 600 題/,$p' runs/exp_add11_${S}_i.txt
cat runs/exp_v12add_${S}.txt
