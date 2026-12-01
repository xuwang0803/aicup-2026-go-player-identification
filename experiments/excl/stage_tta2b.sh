#!/bin/bash
# 8 方向平均第 2 段之二：等 stage_tta2a.sh 抽完 g=2～7（runs/tta_full/extract_g2to7.log 出現「第 2 段抽取結束」），
# LM：12 個模型各算 g=2～7 的盤向量，和原方向（runs/lm/<模型>_test.npz）、g=1（runs/tta_full/<模型>_s1_test.npz）一起取 8 方向算術平均
#   （LM 原始輸出空間、不先正規化，和第 0、1 段相同）→ 訓練集版 PLDA（alpha 0.3、w3／w10，名稱 kgLMT8<模型>）；
# PB：1 段 5 層各方向的每手殘差用 kgx_B_feats.py 算每盤每段加總，和原方向（runs/kgx_B_gamefeat_res_<層>.npz）一起 8 方向平均
#   → 訓練集版 PLDA（和 kgTS* 同設定，名稱 kgTST8<層代號>）；5 級的 6 個 PB 成員沒有轉向資料，不動；
# → v24_add 以第二十六版 e 為基準比三個種子：LM 八方向、PB 八方向、PB＋LM 八方向、PB＋LM 兩方向（第 1 段的參考）。
# 結果 runs/tta_full/exp_tta2.txt。
set -e
cd .
PY="python"
T=runs/tta_full
R=runs
until grep -q "第 2 段抽取結束" runs/tta_full/extract_g2to7.log 2>/dev/null; do sleep 60; done
date '+%F %T 第 2 段後處理開始'
MS="lm31 lm32 lm33 lm34 lm35 lm36 lm41 lm42 lm43 lm44 lm45 lm46"
for M in $MS; do
  for G in 2 3 4 5 6 7; do
    [ -f $T/${M}_s${G}_test.npz ] || "$PY" -I -X utf8 experiments/lm_apply.py --model runs/lm/$M --feat_prefix $T/kg_r1d_res_s$G --out $T/${M}_s${G}_test.npz > $T/lm_apply_${M}_s$G.log 2>&1
  done
  [ -f $T/${M}T8_test.npz ] || "$PY" -I -X utf8 -c "
import numpy as np
a = np.load('runs/lm/$M' + '_test.npz')
s = a['sums'][:, 0, :].copy()
for g in range(1, 8):
    b = np.load('$T/${M}_s%d_test.npz' % g)
    assert (a['key'] == b['key']).all() and (a['cnt'] == b['cnt']).all() and a['sums'].shape == b['sums'].shape, '盤的順序或形狀對不上'
    s += b['sums'][:, 0, :]
out = a['sums'].copy(); out[:, 0, :] = s / 8
np.savez('$T/${M}T8_test.npz', sums=out, cnt=a['cnt'], key=a['key'], src=np.array('八方向平均：' + str(a['src']) + ' ＋ g=1～7'))
print('$M 八方向版已存', out.shape)
"
done
date '+%F %T LM 八方向盤向量完成'
for L in trunkfinal b5 b11 b8 b14; do
  for G in 2 3 4 5 6 7; do
    [ -f $T/gamefeat_res_s${G}_$L.npz ] || OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_feats.py $T/kg_r1d_res_s${G}_$L.npz $T/gamefeat_res_s${G}_$L.npz > $T/gamefeat_res_s${G}_$L.log 2>&1
  done
  [ -f $T/gamefeat_resT8_$L.npz ] || "$PY" -I -X utf8 -c "
import numpy as np
a = np.load('$R/kgx_B_gamefeat_res_$L.npz')
s = a['sums'].copy()
for g in range(1, 8):
    b = np.load('$T/gamefeat_res_s%d_$L.npz' % g)
    assert (a['key'] == b['key']).all() and (a['cnt'] == b['cnt']).all() and a['sums'].shape == b['sums'].shape, '盤或手數對不上'
    s += b['sums']
np.savez('$T/gamefeat_resT8_$L.npz', sums=s / 8, cnt=a['cnt'], key=a['key'], src=np.array('八方向平均：' + str(a['src']) + ' ＋ g=1～7'))
print('$L 八方向每盤加總已存', s.shape)
"
done
date '+%F %T PB 八方向每盤加總完成'
plm() {
  [ -f $T/kgx_B_pldatr_$1T8_w10.npz ] && return
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $T/$1T8_test.npz --layer lm --train runs/lm/$1_train.npz --alpha 0.3 --w 3,10 --name kgLMT8$1 --out_prefix $T/kgx_B_pldatr_$1T8 > $T/pldatr_$1T8.log 2>&1
}
ppb() {  # $1＝層、$2＝PLDA 的 --layer、$3＝名稱代號、$4＝訓練集特徵檔
  [ -f $T/kgx_B_pldatr_T8_$1_w10.npz ] && return
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $T/gamefeat_resT8_$1.npz --layer $2 --train $4 --alpha 0.3 --w 3,10 --name kgTST8$3 --out_prefix $T/kgx_B_pldatr_T8_$1 > $T/pldatr_T8_$1.log 2>&1
}
set -- $MS
while [ $# -gt 0 ]; do plm $1 & [ $# -gt 1 ] && { plm $2 & }; [ $# -gt 2 ] && { plm $3 & }; wait; shift $(( $# < 3 ? $# : 3 )); done
ppb trunkfinal trunkfinal F $R/kgx_B_trainfeat_r1d_res_s1.npz &
ppb b5 trunk_after_block5 5 $R/kgx_B_trainfeat_r1d_res_s1.npz &
ppb b11 trunk_after_block11 11 $R/kgx_B_trainfeat_r1d_res_s1.npz &
wait
ppb b8 trunk_after_block8 8 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz &
ppb b14 trunk_after_block14 14 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz &
wait
for M in $MS; do grep -h "單獨" $T/pldatr_${M}T8.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//; s/（lm，alpha 0.3，訓練集權重 w [0-9]+）//'; done
for L in trunkfinal b5 b11 b8 b14; do grep -h "單獨" $T/pldatr_T8_$L.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//'; done
date '+%F %T PLDA 完成'
H="joseki/head_jsn4pg.npz"
for L in trunkfinal b5 b11 b8 b14 r5k_trunkfinal r5k_b5 r5k_b11; do H="$H,kgx_B_pldatr_s1_${L}_w3.npz,kgx_B_pldatr_s1_${L}_w10.npz"; done
for L in trunkfinal b5 b11 b8 b14; do H="$H,tta_full/kgx_B_pldatr_T2_${L}_w3.npz,tta_full/kgx_B_pldatr_T2_${L}_w10.npz,tta_full/kgx_B_pldatr_T8_${L}_w3.npz,tta_full/kgx_B_pldatr_T8_${L}_w10.npz"; done
LMO=""; LM2=""; LM8=""
for M in $MS; do for W in 3 10; do
  H="$H,lm/kgx_B_pldatr_${M}_w$W.npz,tta_full/kgx_B_pldatr_${M}T2_w$W.npz,tta_full/kgx_B_pldatr_${M}T8_w$W.npz"
  LMO="$LMO,kgLM${M}w$W"; LM2="$LM2,kgLMT2${M}w$W"; LM8="$LM8,kgLMT8${M}w$W"
done; done
LMO=${LMO#,}; LM2=${LM2#,}; LM8=${LM8#,}
M4="JSn4pgjp,JSn4pgjr,JSn4pgjf,JSn4pggf,JSn4pgjn"
PBK="kgTSKFw3,kgTSK5w3,kgTSK11w3,kgTSKFw10,kgTSK5w10,kgTSK11w10"
pbset() { local o=""; for W in 3 10; do for X in F 5 11 8 14; do o="$o,kgTS$1${X}w$W"; done; done; echo "${o#,},$PBK"; }
PBO=$(pbset ""); PB2=$(pbset T2); PB8=$(pbset T8)
SG="sg,sg12,sg11,sg13,sg14,sg15,sgM8"
KG="kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11"
A="JS:2.5:$M4;z:0.3125;sg:2.5:$SG;KG:4:$KG"
for S in 777 99 4242; do
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 --fine --seed $S --base v26e \
    --cfg "v26e|$A;PB:40:$PBO;LM:75:$LMO" --cfg "LM 八方向|$A;PB:40:$PBO;LM:75:$LM8" --cfg "PB 八方向|$A;PB:40:$PB8;LM:75:$LMO" \
    --cfg "PB＋LM 八方向|$A;PB:40:$PB8;LM:75:$LM8" --cfg "PB＋LM 兩方向|$A;PB:40:$PB2;LM:75:$LM2"
done > $T/exp_tta2.txt 2>&1
grep -v Warning $T/exp_tta2.txt | grep "算完" | head -n 7
grep -v Warning $T/exp_tta2.txt | grep "：自我測驗" | grep -v "第二十四版\|^v26e："
date '+%F %T 第 2 段結束'
