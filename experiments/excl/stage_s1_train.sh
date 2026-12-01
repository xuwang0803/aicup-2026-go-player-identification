#!/bin/bash
# 訓練集殘差改成每手都取（stride 1；原本 stride 2），同一批玩家與盤（p3000 種子 0、p4000 種子 1 排除 p3000），
# 讓訓練集每盤平均的雜訊和真實題目（每手都取）一致 → 三層訓練集版 PLDA（w3、w10）→ 在第二十五版上比「換掉 PB 組裡對應的 6 個」。
cd .
PY="python"
R=runs
date '+%F %T 開始'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p3000g8s1_res --players 3000 --games 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 0 > runs/kgtrain_p3000g8s1_res.log 2>&1
echo "p3000 exit=$?"; date '+%F %T'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p4000g8s1_res --players 4000 --games 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 1 --exclude_from $R/kgtrain_p3000g8/meta.npz > runs/kgtrain_p4000g8s1_res.log 2>&1
echo "p4000 exit=$?"; date '+%F %T'
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/kgx_B_trainfeat.py $R/kgx_B_trainfeat_r1d_res_s1.npz $R/kgtrain_p3000g8s1_res $R/kgtrain_p4000g8s1_res > runs/kgx_B_trainfeat_r1d_res_s1.log 2>&1
echo "trainfeat exit=$?"
H=""
for L in b5 b11 trunkfinal; do
  if [ $L = trunkfinal ]; then LAY=trunkfinal; N=F; else LAY=trunk_after_block${L#b}; N=${L#b}; fi
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_res_$L.npz --layer $LAY --train $R/kgx_B_trainfeat_r1d_res_s1.npz --alpha 0.3 --w 3,10 --name kgTS$N --out_prefix $R/kgx_B_pldatr_s1_$L > runs/kgx_B_pldatr_s1_$L.log 2>&1 &
  H="$H,kgx_B_pldatr_s1_${L}_w3.npz,kgx_B_pldatr_s1_${L}_w10.npz"
done
wait
echo "訓練集版 PLDA 完成"
H="joseki/head_jsn4pg.npz$H"
M4="JSn4pgjp,JSn4pgjr,JSn4pgjf,JSn4pggf,JSn4pgjn"
REST="kgTP8w3,kgTP14w3,kgTKFw3,kgTK5w3,kgTK11w3,kgTP8w10,kgTP14w10,kgTKFw10,kgTK5w10,kgTK11w10"
NEW="kgTSFw3,kgTS5w3,kgTS11w3,kgTSFw10,kgTS5w10,kgTS11w10"
OLD="kgTPFw3,kgTP5w3,kgTP11w3,kgTPFw10,kgTP5w10,kgTP11w10"
for MODE in "--fine --seed 777" "--fine --seed 99"; do
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 $MODE --base v25 \
    --cfg "v25|JS:2.5:$M4" --cfg "v25 三層換 s1|JS:2.5:$M4;PB:40:$NEW,$REST" --cfg "v25 加 s1 γ40|JS:2.5:$M4;PB:40:$OLD,$REST,$NEW" --cfg "v25 加 s1 γ48|JS:2.5:$M4;PB:48:$OLD,$REST,$NEW"
done > runs/exp_v25add_s1.txt 2>&1
echo "比較 exit=$?"
grep -h "單獨" runs/kgx_B_pldatr_s1_*.log | sed -E 's/（C:[^，]*，//; s/；已存到.*//'
grep -v Warning runs/exp_v25add_s1.txt | grep "：自我測驗"
date '+%F %T 每手訓練集殘差這一段結束'
