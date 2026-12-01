#!/bin/bash
# 訓練集混入 PLDA（experiments/kgx_B_plda_tr.py）的其餘 10 個 PB 成員：同一批訓練集玩家（3,000＋4,000 人、同樣的盤，和 runs/kgtrain_p*g8s2_res 相同的參數）
# 再抽 5 級段位的三層殘差、1 段的第 9、15 層殘差 → 每盤平均（kgx_B_trainfeat.py）→ PLDA（alpha 0.3：w 3、10；alpha 3：w 1）
# → 疊到第十九版：PB 組 16 個成員全部換成訓練集版比較（v18b_add.py），再用 cand_se_add.py 算以候選為單位的標準誤。
cd .
PY="python"
R=runs
COMMON="--games 8 --stride 2 --k_from 7 --resid --workers 12 --bs 256"
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p3000g8s2_r5k_res --players 3000 $COMMON --seed 0 --profile rank_5k > runs/kgtrain_p3000g8s2_r5k_res.log 2>&1
echo "5 級 3000 人 exit=$?"
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p4000g8s2_r5k_res --players 4000 $COMMON --seed 1 --exclude_from $R/kgtrain_p3000g8/meta.npz --profile rank_5k > runs/kgtrain_p4000g8s2_r5k_res.log 2>&1
echo "5 級 4000 人 exit=$?"
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p3000g8s2_res_b8b14 --players 3000 $COMMON --seed 0 --layers trunk_after_block8,trunk_after_block14 > runs/kgtrain_p3000g8s2_res_b8b14.log 2>&1
echo "1 段第 9、15 層 3000 人 exit=$?"
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_p4000g8s2_res_b8b14 --players 4000 $COMMON --seed 1 --exclude_from $R/kgtrain_p3000g8/meta.npz --layers trunk_after_block8,trunk_after_block14 > runs/kgtrain_p4000g8s2_res_b8b14.log 2>&1
echo "1 段第 9、15 層 4000 人 exit=$?"
# 新抽的盤與手要和原本的 runs/kgtrain_p*g8s2_res 完全相同
"$PY" -I -X utf8 -c "
import numpy as np
for a, b in [('p3000g8s2_res', 'p3000g8s2_r5k_res'), ('p4000g8s2_res', 'p4000g8s2_r5k_res'), ('p3000g8s2_res', 'p3000g8s2_res_b8b14'), ('p4000g8s2_res', 'p4000g8s2_res_b8b14')]:
    x, y = [np.load(f'runs/kgtrain_{d}/meta.npz', allow_pickle=False) for d in (a, b)]
    same = all((x[k] == y[k]).all() for k in ['row', 'k', 'n'])
    print(b, '盤與手和原本相同' if same else '盤或手和原本不同！', y['layers'], y['profile'])
"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$PY" -I -X utf8 experiments/kgx_B_trainfeat.py $R/kgx_B_trainfeat_r5k_res.npz $R/kgtrain_p3000g8s2_r5k_res $R/kgtrain_p4000g8s2_r5k_res > runs/kgx_B_trainfeat_r5k_res.log 2>&1
"$PY" -I -X utf8 experiments/kgx_B_trainfeat.py $R/kgx_B_trainfeat_r1d_res_b8b14.npz $R/kgtrain_p3000g8s2_res_b8b14 $R/kgtrain_p4000g8s2_res_b8b14 > runs/kgx_B_trainfeat_r1d_res_b8b14.log 2>&1
grep -h -v Warning runs/kgx_B_trainfeat_r5k_res.log runs/kgx_B_trainfeat_r1d_res_b8b14.log
for L in b5 b11 trunkfinal; do
  LL=$([ "$L" = "trunkfinal" ] && echo trunkfinal || echo trunk_after_block${L#b}); N=${L/trunkfinal/F}; N=${N#b}
  "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_r5k_$L.npz --train $R/kgx_B_trainfeat_r5k_res.npz --layer $LL --alpha 0.3 --w 3,10 --name kgTK$N --out_prefix $R/kgx_B_pldatr_r5k_$L > runs/kgx_B_pldatr_r5k_$L.log 2>&1 &
  "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_r5k_$L.npz --train $R/kgx_B_trainfeat_r5k_res.npz --layer $LL --alpha 3 --w 1 --name kgTK${N}a3 --out_prefix $R/kgx_B_pldatr_r5k_${L}a3 > runs/kgx_B_pldatr_r5k_${L}a3.log 2>&1 &
done
wait
for L in b8 b14; do
  N=${L#b}
  "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_res_$L.npz --train $R/kgx_B_trainfeat_r1d_res_b8b14.npz --layer trunk_after_block$N --alpha 0.3 --w 3,10 --name kgTP$N --out_prefix $R/kgx_B_pldatr_res_$L > runs/kgx_B_pldatr_res_$L.log 2>&1 &
  "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/kgx_B_gamefeat_res_$L.npz --train $R/kgx_B_trainfeat_r1d_res_b8b14.npz --layer trunk_after_block$N --alpha 3 --w 1 --name kgTP${N}a3 --out_prefix $R/kgx_B_pldatr_res_${L}a3 > runs/kgx_B_pldatr_res_${L}a3.log 2>&1 &
done
wait
grep -h "單獨" runs/kgx_B_pldatr_r5k_*.log runs/kgx_B_pldatr_res_b8*.log runs/kgx_B_pldatr_res_b14*.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//'
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PB19="kgRPF,kgRP5,kgRP11,kgRPFa3,kgRP5a3,kgRP11a3,kgRP8,kgRP14,kgRP8a3,kgRP14a3,kgKP5,kgKP11,kgKPF,kgKP5a3,kgKP11a3,kgKPFa3"
A3="kgTPFa3w1,kgTP5a3w1,kgTP11a3w1,kgTP8a3w1,kgTP14a3w1,kgTKFa3w1,kgTK5a3w1,kgTK11a3w1"
W10="kgTPFw10,kgTP5w10,kgTP11w10,kgTP8w10,kgTP14w10,kgTKFw10,kgTK5w10,kgTK11w10"
W3="kgTPFw3,kgTP5w3,kgTP11w3,kgTP8w3,kgTP14w3,kgTKFw3,kgTK5w3,kgTK11w3"
H="kgx_B_plda_r5k_b5.npz,kgx_B_plda_r5k_b11.npz,kgx_B_plda_r5k_trunkfinal.npz,kgx_B_plda_r5k_b5_a3.npz,kgx_B_plda_r5k_b11_a3.npz,kgx_B_plda_r5k_trunkfinal_a3.npz"
for L in trunkfinal b5 b11 b8 b14; do H="$H,kgx_B_pldatr_res_${L}_w3.npz,kgx_B_pldatr_res_${L}_w10.npz,kgx_B_pldatr_res_${L}a3_w1.npz"; done
for L in trunkfinal b5 b11; do H="$H,kgx_B_pldatr_r5k_${L}_w3.npz,kgx_B_pldatr_r5k_${L}_w10.npz,kgx_B_pldatr_r5k_${L}a3_w1.npz"; done
"$PY" -I -X utf8 experiments/selftest_v17v18/v18b_add.py --heads $H --cfg "第十九版（基準）|PB:16:$PB19" \
  --cfg "16 個全換（alpha0.3 w10、alpha3 w1）|PB:16:$W10,$A3" --cfg "16 個全換（alpha0.3 w3、alpha3 w1）|PB:16:$W3,$A3" \
  --cfg "16 個全換（w10）γ14|PB:14:$W10,$A3" --cfg "16 個全換（w10）γ18|PB:18:$W10,$A3" \
  --cfg "16 個全換（w3）γ14|PB:14:$W3,$A3" --cfg "16 個全換（w3）γ18|PB:18:$W3,$A3" > runs/exp_v19add_pldatr16.txt 2>&1
echo "比較 exit=$?"
grep -v Warning runs/exp_v19add_pldatr16.txt
for W in "$W10" "$W3"; do
  "$PY" -I -X utf8 experiments/selftest_v17v18/cand_se_add.py --heads $H --base "PB:16:$PB19" --cfg "PB:16:$W,$A3" 2>&1 | grep -v Warning
done
echo "訓練集混入 PLDA 這一段結束"
