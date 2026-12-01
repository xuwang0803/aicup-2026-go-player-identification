#!/bin/bash
# PB 組其餘 10 個成員也改用「每手都取」（stride 1）的訓練集殘差：5 級段位三層（kgTK→kgTSK）、1 段第 9、15 層（kgTP8／14→kgTS8／14）。
# 同一批玩家與盤（p3000 種子 0、p4000 種子 1 排除 p3000），抽完先核對盤與手和 runs/kgtrain_p*g8s1_res 完全相同，
# → 每盤平均 → 訓練集版 PLDA（alpha 0.3：w 3、10）→ 在第二十五版上比「16 個全換」（兩個抽樣種子）。
cd .
PY="python"
R=runs
COMMON="--games 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256"
date '+%F %T 開始'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p3000g8s1_r5k_res --players 3000 $COMMON --seed 0 --profile rank_5k > runs/kgtrain_p3000g8s1_r5k_res.log 2>&1
echo "5 級 3000 人 exit=$?"; date '+%F %T'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p4000g8s1_r5k_res --players 4000 $COMMON --seed 1 --exclude_from $R/kgtrain_p3000g8/meta.npz --profile rank_5k > runs/kgtrain_p4000g8s1_r5k_res.log 2>&1
echo "5 級 4000 人 exit=$?"; date '+%F %T'
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/kgx_B_trainfeat.py $R/kgx_B_trainfeat_r5k_res_s1.npz $R/kgtrain_p3000g8s1_r5k_res $R/kgtrain_p4000g8s1_r5k_res > runs/kgx_B_trainfeat_r5k_res_s1.log 2>&1 &
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p3000g8s1_res_b8b14 --players 3000 $COMMON --seed 0 --layers trunk_after_block8,trunk_after_block14 > runs/kgtrain_p3000g8s1_res_b8b14.log 2>&1
echo "1 段第 9、15 層 3000 人 exit=$?"; date '+%F %T'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p4000g8s1_res_b8b14 --players 4000 $COMMON --seed 1 --exclude_from $R/kgtrain_p3000g8/meta.npz --layers trunk_after_block8,trunk_after_block14 > runs/kgtrain_p4000g8s1_res_b8b14.log 2>&1
echo "1 段第 9、15 層 4000 人 exit=$?"; date '+%F %T'
wait
echo "5 級每盤平均 exit（見 runs/kgx_B_trainfeat_r5k_res_s1.log）"
"$PY" -I -X utf8 -c "
import numpy as np
for a, b in [('p3000g8s1_res', 'p3000g8s1_r5k_res'), ('p4000g8s1_res', 'p4000g8s1_r5k_res'), ('p3000g8s1_res', 'p3000g8s1_res_b8b14'), ('p4000g8s1_res', 'p4000g8s1_res_b8b14')]:
    x, y = [np.load(f'runs/kgtrain_{d}/meta.npz', allow_pickle=False) for d in (a, b)]
    same = all((x[k] == y[k]).all() for k in ['row', 'k', 'n'])
    print(b, '盤與手和原本相同' if same else '盤或手和原本不同！', y['layers'], y['profile'])
"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/kgx_B_trainfeat.py $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz $R/kgtrain_p3000g8s1_res_b8b14 $R/kgtrain_p4000g8s1_res_b8b14 > runs/kgx_B_trainfeat_r1d_res_b8b14_s1.log 2>&1
echo "第 9、15 層每盤平均 exit=$?"
grep -h -v Warning runs/kgx_B_trainfeat_r5k_res_s1.log runs/kgx_B_trainfeat_r1d_res_b8b14_s1.log | tail -n 6
for L in b5 b11 trunkfinal; do
  if [ $L = trunkfinal ]; then LAY=trunkfinal; N=F; else LAY=trunk_after_block${L#b}; N=${L#b}; fi
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_r5k_$L.npz --layer $LAY --train $R/kgx_B_trainfeat_r5k_res_s1.npz --alpha 0.3 --w 3,10 --name kgTSK$N --out_prefix $R/kgx_B_pldatr_s1_r5k_$L > runs/kgx_B_pldatr_s1_r5k_$L.log 2>&1 &
done
for L in b8 b14; do
  N=${L#b}
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_res_$L.npz --layer trunk_after_block$N --train $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz --alpha 0.3 --w 3,10 --name kgTS$N --out_prefix $R/kgx_B_pldatr_s1_$L > runs/kgx_B_pldatr_s1_$L.log 2>&1 &
done
wait
echo "其餘 10 個訓練集版 PLDA 完成"
grep -h "單獨" runs/kgx_B_pldatr_s1_r5k_*.log runs/kgx_B_pldatr_s1_b8.log runs/kgx_B_pldatr_s1_b14.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//'
H="joseki/head_jsn4pg.npz"
for L in trunkfinal b5 b11 b8 b14 r5k_trunkfinal r5k_b5 r5k_b11; do H="$H,kgx_B_pldatr_s1_${L}_w3.npz,kgx_B_pldatr_s1_${L}_w10.npz"; done
M4="JSn4pgjp,JSn4pgjr,JSn4pgjf,JSn4pggf,JSn4pgjn"
REST="kgTP8w3,kgTP14w3,kgTKFw3,kgTK5w3,kgTK11w3,kgTP8w10,kgTP14w10,kgTKFw10,kgTK5w10,kgTK11w10"
NEW6="kgTSFw3,kgTS5w3,kgTS11w3,kgTSFw10,kgTS5w10,kgTS11w10"
ALL16="$NEW6,kgTS8w3,kgTS14w3,kgTSKFw3,kgTSK5w3,kgTSK11w3,kgTS8w10,kgTS14w10,kgTSKFw10,kgTSK5w10,kgTSK11w10"
W10="kgTSFw10,kgTS5w10,kgTS11w10,kgTS8w10,kgTS14w10,kgTSKFw10,kgTSK5w10,kgTSK11w10"
for MODE in "--fine --seed 777" "--fine --seed 99"; do
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -X utf8 experiments/excl/v24_add.py --heads $H --nset 8 $MODE --base v25 \
    --cfg "v25|JS:2.5:$M4" --cfg "v25 三層換 s1|JS:2.5:$M4;PB:40:$NEW6,$REST" \
    --cfg "v25 十六個全換 s1|JS:2.5:$M4;PB:40:$ALL16" --cfg "v25 十六個全換 s1 γ34|JS:2.5:$M4;PB:34:$ALL16" \
    --cfg "v25 十六個全換 s1 γ46|JS:2.5:$M4;PB:46:$ALL16" --cfg "v25 全換 s1 只 w10|JS:2.5:$M4;PB:40:$W10"
done > runs/exp_v25add_s1all.txt 2>&1
echo "比較 exit=$?"
grep -v Warning runs/exp_v25add_s1all.txt | grep "：自我測驗"
date '+%F %T 其餘十個每手殘差這一段結束'
