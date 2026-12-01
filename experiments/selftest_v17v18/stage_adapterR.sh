#!/bin/bash
# 轉換層改吃選擇殘差（研究清單 P1b）：同樣 7,000 位訓練玩家（p3000 種子 0、p4000 種子 1 排除 p3000），每隔一手、第 7 手以後的三層殘差
# → 練殘差版轉換層（30,000 步，套用到新題的殘差窗口）→ 每盤平均 → PLDA（kgAdRP）。比較另外手動做（以新的基準）。
cd .
PY="python"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir runs/kgtrain_p3000g8s2_res --players 3000 --games 8 --stride 2 --k_from 7 --resid --workers 12 --bs 256 --seed 0 > runs/kgtrain_p3000g8s2_res.log 2>&1
echo "extract p3000 exit=$?"
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir runs/kgtrain_p4000g8s2_res --players 4000 --games 8 --stride 2 --k_from 7 --resid --exclude_from runs/kgtrain_p3000g8/meta.npz --workers 12 --bs 256 --seed 1 > runs/kgtrain_p4000g8s2_res.log 2>&1
echo "extract p4000 exit=$?"
"$PY" -I -X utf8 experiments/kg_adapter.py --train_dir runs/kgtrain_p3000g8s2_res,runs/kgtrain_p4000g8s2_res --apply runs/win/kg_r1d_res_b5.npz,runs/win/kg_r1d_res_b11.npz,runs/win/kg_r1d_res_trunkfinal.npz --out_win runs/win/kgAdR.npz --steps 30000 > runs/kg_adapterR.log 2>&1
echo "adapter exit=$?"
"$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kgAdR.npz runs/kgx_B_gamefeat_kgAdR.npz > runs/kgx_B_gamefeat_kgAdR.log 2>&1
"$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_kgAdR.npz --mode all --pca 0 --alpha 0.3 --name kgAdRP --out runs/kgx_B_plda_kgAdR.npz > runs/kgx_B_plda_kgAdR.log 2>&1
echo "plda exit=$?"
grep -v Warning runs/kgtrain_p3000g8s2_res.log | tail -n 1
grep -v Warning runs/kgtrain_p4000g8s2_res.log | tail -n 1
grep -v Warning runs/kg_adapterR.log | grep -E "玩家|step 30,000|已存" | tail -n 4
grep -h "單獨" runs/kgx_B_plda_kgAdR.log | cut -c1-200
echo "殘差版轉換層這一段結束"
