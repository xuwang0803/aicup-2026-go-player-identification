#!/bin/bash
# 第 3 關：等訓練棋局特徵抽完 → 練轉換層並套到新題窗口（runs/win/kgAd.npz）→ 線性分類頭（同 v2）與 PLDA → 疊到第十六版比較。
cd .
PY="python"
S=experiments/selftest_v17v18
until [ -f runs/kgtrain_p3000g8/meta.npz ]; do sleep 30; done
sleep 10
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
"$PY" -I -X utf8 experiments/kg_adapter.py --train_dir runs/kgtrain_p3000g8 --out_win runs/win/kgAd.npz --steps 20000 > runs/kg_adapter.log 2>&1
echo "adapter exit=$?"
"$PY" -I -X utf8 experiments/selftest_head.py --models "kgAd=kgAd" --save_heads runs/heads_kgAd.npz > runs/exp_head_kgAd.txt 2>&1
echo "head exit=$?"
"$PY" -I -X utf8 experiments/kgx_B_feats.py runs/win/kgAd.npz runs/kgx_B_gamefeat_kgAd.npz > runs/kgx_B_gamefeat_kgAd.log 2>&1
"$PY" -I -X utf8 experiments/kgx_B_plda.py --feat runs/kgx_B_gamefeat_kgAd.npz --mode all --pca 0 --alpha 0.3 --name kgAdP --out runs/kgx_B_plda_kgAd.npz > runs/kgx_B_plda_kgAd.log 2>&1
echo "plda exit=$?"
"$PY" -I -X utf8 $S/v16_add.py --heads heads_kgAd.npz,kgx_B_plda_kgAd.npz --join "KG=kgAd;sg=kgAd;PB=kgAdP" --sep "kgAd,kgAdP" --gammas "1,2,3,4" > runs/exp_v16add_kgAd.txt 2>&1
echo "v16add exit=$?"
grep -v Warning runs/kg_adapter.log | tail -n 6
grep -E "單獨 s1500|s1500 γ2" runs/exp_head_kgAd.txt | head -n 3
grep -h "單獨" runs/kgx_B_plda_kgAd.log | cut -c1-120
cat runs/exp_v16add_kgAd.txt
