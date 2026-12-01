#!/bin/bash
# PB 組的兩方向平均（8 方向平均第 1 段的延伸，只用 CPU）：1 段設定的 5 層（trunkfinal、b5、b11、b8、b14），
# 把 g=1 的每手殘差（runs/tta_full/kg_r1d_res_s1_{層}.npz）用 kgx_B_feats.py 算成每盤每段加總，
# 和原方向（runs/kgx_B_gamefeat_res_{層}.npz，來源 runs/win/kg_r1d_res_{層}.npz）平均 → 訓練集版 PLDA（和 kgTS* 同設定：
# alpha 0.3、w3／w10；trunkfinal／b5／b11 用 kgx_B_trainfeat_r1d_res_s1.npz，b8／b14 用 kgx_B_trainfeat_r1d_res_b8b14_s1.npz）
# → v24_add 以第二十六版 e 為基準比三個種子：PB 兩方向（1 段 10 個換掉，5 級 6 個不動）、PB＋LM 都兩方向、LM 兩方向（對照）。
# 結果 runs/tta_full/exp_tta_pb2.txt。
set -e
cd .
PY="python"
T=runs/tta_full
R=runs
date '+%F %T PB 兩方向開始'
for L in trunkfinal b5 b11 b8 b14; do
  [ -f $T/gamefeat_res_s1_$L.npz ] || OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_feats.py $T/kg_r1d_res_s1_$L.npz $T/gamefeat_res_s1_$L.npz > $T/gamefeat_res_s1_$L.log 2>&1
  [ -f $T/gamefeat_resT2_$L.npz ] || "$PY" -I -X utf8 -c "
import numpy as np
a = np.load('$R/kgx_B_gamefeat_res_$L.npz'); b = np.load('$T/gamefeat_res_s1_$L.npz')
assert (a['key'] == b['key']).all() and (a['cnt'] == b['cnt']).all() and a['sums'].shape == b['sums'].shape, '盤或手數對不上'
np.savez('$T/gamefeat_resT2_$L.npz', sums=(a['sums'] + b['sums']) / 2, cnt=a['cnt'], key=a['key'], src=np.array('兩方向平均：' + str(a['src']) + ' ＋ g=1'))
print('$L 兩方向每盤加總已存', a['sums'].shape)
"
done
date '+%F %T 每盤加總完成'
plda() {  # $1＝層、$2＝PLDA 的 --layer、$3＝名稱代號、$4＝訓練集特徵檔
  [ -f $T/kgx_B_pldatr_T2_$1_w10.npz ] && return
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $T/gamefeat_resT2_$1.npz --layer $2 --train $4 --alpha 0.3 --w 3,10 --name kgTST2$3 --out_prefix $T/kgx_B_pldatr_T2_$1 > $T/pldatr_T2_$1.log 2>&1
}
plda trunkfinal trunkfinal F $R/kgx_B_trainfeat_r1d_res_s1.npz &
plda b5 trunk_after_block5 5 $R/kgx_B_trainfeat_r1d_res_s1.npz &
plda b11 trunk_after_block11 11 $R/kgx_B_trainfeat_r1d_res_s1.npz &
wait
plda b8 trunk_after_block8 8 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz &
plda b14 trunk_after_block14 14 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz &
wait
for L in trunkfinal b5 b11 b8 b14; do grep -h "單獨" $T/pldatr_T2_$L.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//'; done
date '+%F %T PLDA 完成'
H="joseki/head_jsn4pg.npz"
for L in trunkfinal b5 b11 b8 b14 r5k_trunkfinal r5k_b5 r5k_b11; do H="$H,kgx_B_pldatr_s1_${L}_w3.npz,kgx_B_pldatr_s1_${L}_w10.npz"; done
for L in trunkfinal b5 b11 b8 b14; do H="$H,tta_full/kgx_B_pldatr_T2_${L}_w3.npz,tta_full/kgx_B_pldatr_T2_${L}_w10.npz"; done
LMO=""; LMT=""
for M in lm31 lm32 lm33 lm34 lm35 lm36 lm41 lm42 lm43 lm44 lm45 lm46; do for W in 3 10; do H="$H,lm/kgx_B_pldatr_${M}_w$W.npz,tta_full/kgx_B_pldatr_${M}T2_w$W.npz"; LMO="$LMO,kgLM${M}w$W"; LMT="$LMT,kgLMT2${M}w$W"; done; done
LMO=${LMO#,}; LMT=${LMT#,}
M4="JSn4pgjp,JSn4pgjr,JSn4pgjf,JSn4pggf,JSn4pgjn"
PBK="kgTSKFw3,kgTSK5w3,kgTSK11w3,kgTSKFw10,kgTSK5w10,kgTSK11w10"
PBO="kgTSFw3,kgTS5w3,kgTS11w3,kgTS8w3,kgTS14w3,kgTSFw10,kgTS5w10,kgTS11w10,kgTS8w10,kgTS14w10,$PBK"
PBT="kgTST2Fw3,kgTST25w3,kgTST211w3,kgTST28w3,kgTST214w3,kgTST2Fw10,kgTST25w10,kgTST211w10,kgTST28w10,kgTST214w10,$PBK"
SG="sg,sg12,sg11,sg13,sg14,sg15,sgM8"
KG="kgA_mlpc256,kgA_mlpc256_s1,kgRF,kgR5,kgR11"
A="JS:2.5:$M4;z:0.3125;sg:2.5:$SG;KG:4:$KG"
for S in 777 99 4242; do
  OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 --fine --seed $S --base v26e \
    --cfg "v26e|$A;PB:40:$PBO;LM:75:$LMO" --cfg "PB 兩方向|$A;PB:40:$PBT;LM:75:$LMO" --cfg "PB＋LM 兩方向|$A;PB:40:$PBT;LM:75:$LMT" --cfg "LM 兩方向|$A;PB:40:$PBO;LM:75:$LMT"
done > $T/exp_tta_pb2.txt 2>&1
grep -v Warning $T/exp_tta_pb2.txt | grep "算完" | head -n 6
grep -v Warning $T/exp_tta_pb2.txt | grep "：自我測驗" | grep -v "第二十四版\|^v26e："
date '+%F %T PB 兩方向結束'
