#!/bin/bash
# 全部資料（每人最多約 48 盤）下 9,000 步比 6,000 步好很多（種子 0：lm21L 單獨 0.5600／0.5609，lm21 0.5388／0.5394），所以改排程：
# 1. 種子 1～5 改練 9,000 步（lm22L～lm26L；資料、dropout 0.1 都和 lm21L 相同），背景做 PLDA 與正式分數檔。
# 2. lm21X：種子 0、12,000 步，看再練久一點還有沒有幫助（決定第三批資料的步數）。
# 3. 容量變體改用 9,000 步：lm21H9（每手 MLP 寬度 768）、lm21E9（盤向量 512 維）。
# 4. 第三批訓練資料（和 stage_more5.sh 相同的 A、B 兩步），等 CPU 上的第二十六版 c 比較與權重重調（stage_v26c_cmp2.sh）結束才開始，避免搶 CPU。
cd .
PY="python"
R=runs
MORE=$R/kgtrain_more16s1_res,$R/kgtrain_more40s1_res
post() {  # $1＝模型名：自我測驗版 PLDA 與正式分數檔
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/lm/$1_test.npz --layer lm --train $R/lm/$1_train.npz --alpha 0.3 --w 3,10 --name kgLM$1 --out_prefix $R/lm/kgx_B_pldatr_$1 > runs/lm/pldatr_$1.log 2>&1
  grep -h "單獨" runs/lm/pldatr_$1.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//; s/（lm，alpha 0.3，訓練集權重 w [0-9]+）//'
  for W in 3 10; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_prod_tr.py --feat $R/lm/$1_test.npz --layer lm --train $R/lm/$1_train.npz --alpha 0.3 --w $W --out $R/head/kgLM$1w$W.npz > $R/head/kgLM$1w$W.log 2>&1 || echo "kgLM$1w$W 失敗"
  done
}
fit() {  # $1＝模型名，其餘＝kg_lm3_train.py 參數
  local T=$1; shift
  "$PY" -I -X utf8 experiments/kg_lm3_train.py --out_prefix $R/lm/$T --more $MORE --drop 0.1 "$@" > runs/lm/$T.log 2>&1
  echo "$T exit=$? $(date '+%T') $(grep 'step [0-9,]* loss' runs/lm/$T.log | tail -n 1)"
}
date '+%F %T 開始'
for S in 22 23 24 25 26; do fit lm${S}L --seed $((S-21)) --steps 9000; post lm${S}L & done
wait
date '+%F %T 九千步重練結束'
fit lm21X --seed 0 --steps 12000; post lm21X &
fit lm21H9 --seed 0 --steps 9000 --hid 768; post lm21H9 &
fit lm21E9 --seed 0 --steps 9000 --dim 512; post lm21E9 &
wait
date '+%F %T 一萬二千步與容量變體結束'
until grep -q "權重重調結束" runs/stage_v26c_cmp2.log 2>/dev/null; do sleep 60; done
date '+%F %T 第三批 A 開始'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_new48s1_res --players 10000 --games 48 --min_more 8 --new_players --include_held \
  --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 14 --exclude_from $R/kgtrain_p3000g8s1_res/meta.npz,$R/kgtrain_p4000g8s1_res/meta.npz > runs/kgtrain_new48s1_res.log 2>&1
echo "A exit=$? $(date '+%T')"; grep -v Warning runs/kgtrain_new48s1_res.log | grep "新玩家\|完成："
date '+%F %T 第三批 B 開始'
"$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $R/kgtrain_more72s1_res --players 7000 --games 32 --min_more 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 13 \
  --more_from $R/kgtrain_p3000g8s1_res/meta.npz,$R/kgtrain_p4000g8s1_res/meta.npz,$R/kgtrain_more16s1_res/meta.npz,$R/kgtrain_more40s1_res/meta.npz > runs/kgtrain_more72s1_res.log 2>&1
echo "B exit=$? $(date '+%T')"; grep -v Warning runs/kgtrain_more72s1_res.log | grep "同一批\|完成："
date '+%F %T 第三批結束'
