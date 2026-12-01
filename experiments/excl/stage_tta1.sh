#!/bin/bash
# 8 方向平均第 1 段（研究結論_1116.md 2.1 第 3 項；第 0 段判定 go，建議方向 g=1，runs/tta/stage0_diag.txt）。
# 全部 14,200 盤多抽一個方向 g=1（runs/tta_full，抽取另外在背景跑）→ 24 個 LM（lm31～36、lm41～46）算 g=1 盤向量，
# 和原方向平均成兩方向版 (v0+v1)/2（LM 原始輸出空間直接平均，和第 0 段的定義相同）→ 訓練集版 PLDA（alpha 0.3，w3／w10）
# → v24_add 以第二十六版 e 為基準比三個抽樣種子：
#   兩方向換掉＝LM 組 24 個換成兩方向版 γ75；兩方向另一組＝原 LM 組 γ75＋兩方向版另成一組 γ20／40；
#   對照＝原 LM 組 γ95／115（只加權重，避免把加權重的效果算成兩方向平均的）。
# 結果 runs/tta_full/exp_tta1.txt；等 runs/tta_full/sym_stats.json 出現、暫存檔清掉才開始。
set -e
cd .
PY="python"
T=runs/tta_full
until [ -f $T/sym_stats.json ] && ! ls $T/_tmp_* >/dev/null 2>&1 && [ -f $T/kg_r1d_res_s1_trunkfinal.npz ]; do sleep 60; done
date '+%F %T 第 1 段開始（抽取已完成）'
MS="lm31 lm32 lm33 lm34 lm35 lm36 lm41 lm42 lm43 lm44 lm45 lm46"
for M in $MS; do
  [ -f $T/${M}_s1_test.npz ] || "$PY" -I -X utf8 experiments/lm_apply.py --model runs/lm/$M --feat_prefix $T/kg_r1d_res_s1 --out $T/${M}_s1_test.npz > $T/lm_apply_${M}.log 2>&1
  [ -f $T/${M}T2_test.npz ] || "$PY" -I -X utf8 -c "
import numpy as np, sys
a = np.load('runs/lm/$M' + '_test.npz'); b = np.load('$T/${M}_s1_test.npz')
assert (a['key'] == b['key']).all() and a['sums'].shape == b['sums'].shape and (a['cnt'] == b['cnt']).all(), '盤的順序或形狀對不上'
s = a['sums'].copy(); s[:, 0, :] = (a['sums'][:, 0, :] + b['sums'][:, 0, :]) / 2
np.savez('$T/${M}T2_test.npz', sums=s, cnt=a['cnt'], key=a['key'], src=np.array('兩方向平均 (v0+v1)/2：' + str(a['src']) + ' ＋ g=1'))
print('$M 兩方向版已存', s.shape)
"
done
date '+%F %T 盤向量完成'
plda() {
  [ -f $T/kgx_B_pldatr_$1T2_w10.npz ] && return
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $T/$1T2_test.npz --layer lm --train runs/lm/$1_train.npz --alpha 0.3 --w 3,10 --name kgLMT2$1 --out_prefix $T/kgx_B_pldatr_$1T2 > $T/pldatr_$1T2.log 2>&1
}
set -- $MS
while [ $# -gt 0 ]; do plda $1 & [ $# -gt 1 ] && { plda $2 & }; [ $# -gt 2 ] && { plda $3 & }; wait; shift $(( $# < 3 ? $# : 3 )); done
for M in $MS; do grep -h "單獨" $T/pldatr_${M}T2.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//; s/（lm，alpha 0.3，訓練集權重 w [0-9]+）//'; done
date '+%F %T PLDA 完成'
H="joseki/head_jsn4pg.npz"
for L in trunkfinal b5 b11 b8 b14 r5k_trunkfinal r5k_b5 r5k_b11; do H="$H,kgx_B_pldatr_s1_${L}_w3.npz,kgx_B_pldatr_s1_${L}_w10.npz"; done
L=""; LT=""
for M in $MS; do for W in 3 10; do H="$H,lm/kgx_B_pldatr_${M}_w$W.npz,tta_full/kgx_B_pldatr_${M}T2_w$W.npz"; L="$L,kgLM${M}w$W"; LT="$LT,kgLMT2${M}w$W"; done; done
L=${L#,}; LT=${LT#,}
M4="JSn4pgjp,JSn4pgjr,JSn4pgjf,JSn4pggf,JSn4pgjn"
PB="kgTSFw3,kgTS5w3,kgTS11w3,kgTS8w3,kgTS14w3,kgTSKFw3,kgTSK5w3,kgTSK11w3,kgTSFw10,kgTS5w10,kgTS11w10,kgTS8w10,kgTS14w10,kgTSKFw10,kgTSK5w10,kgTSK11w10"
SG="sg,sg12,sg11,sg13,sg14,sg15,sgM8"
KG="kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11"
A="JS:2.5:$M4;PB:40:$PB;z:0.3125;sg:2.5:$SG;KG:4:$KG"
for S in 777 99 4242; do
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 --fine --seed $S --base v26e \
    --cfg "v26e|$A;LM:75:$L" --cfg "兩方向換掉|$A;LM:75:$LT" --cfg "兩方向另一組 γ20|$A;LM:75:$L;LT:20:$LT" --cfg "兩方向另一組 γ40|$A;LM:75:$L;LT:40:$LT" \
    --cfg "對照 LM γ95|$A;LM:95:$L" --cfg "對照 LM γ115|$A;LM:115:$L"
done > $T/exp_tta1.txt 2>&1
grep -v Warning $T/exp_tta1.txt | grep "算完" | head -n 8
grep -v Warning $T/exp_tta1.txt | grep "：自我測驗" | grep -v "第二十四版\|^v26e："
date '+%F %T 第 1 段結束'
