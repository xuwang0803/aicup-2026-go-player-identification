#!/bin/bash
# 第四批抽完後（stage_more9.sh 印出「第四批結束」）重練注意力模型：全部訓練資料（第一～四批），18,000 步、寬度 768、dropout 0.1，
# 種子 0～5 → lm41～lm46，每個做 PLDA（w3／w10）與正式分數檔。11/16 lm31Y（15,000 步）比 lm31（12,000 步）單獨高 0.006，資料又多約 40%，所以步數再加。
# 可以重複執行：_test.npz 已存在的模型跳過，後處理三個檔都在也跳過。
cd .
PY="python"
R=runs
until grep -q "第四批結束\|停止" runs/stage_more9.log 2>/dev/null; do sleep 60; done
grep -q "第四批結束" runs/stage_more9.log || { echo "第四批沒有完成，停止"; exit 1; }
date '+%F %T 開始'
MORE=$R/kgtrain_more16s1_res,$R/kgtrain_more40s1_res,$R/kgtrain_new48s1_res,$R/kgtrain_more72s1_res,$R/kgtrain_more72r_res,$R/kgtrain_more120c0_res,$R/kgtrain_more120c1_res,$R/kgtrain_more120c2_res,$R/kgtrain_more120c3_res
post() {  # $1＝模型名：自我測驗版 PLDA 與正式分數檔；都做完了就跳過
  if [ -f $R/lm/kgx_B_pldatr_$1_w10.npz ] && [ -f $R/head/kgLM$1w3.npz ] && [ -f $R/head/kgLM$1w10.npz ]; then echo "kgLM$1 後處理已做完，跳過"; return; fi
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_plda_tr.py --feat $R/lm/$1_test.npz --layer lm --train $R/lm/$1_train.npz --alpha 0.3 --w 3,10 --name kgLM$1 --out_prefix $R/lm/kgx_B_pldatr_$1 > runs/lm/pldatr_$1.log 2>&1
  grep -h "單獨" runs/lm/pldatr_$1.log | sed -E 's/（C:[^，]*，/（/; s/；已存到.*//; s/（lm，alpha 0.3，訓練集權重 w [0-9]+）//'
  for W in 3 10; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_prod_tr.py --feat $R/lm/$1_test.npz --layer lm --train $R/lm/$1_train.npz --alpha 0.3 --w $W --out $R/head/kgLM$1w$W.npz > $R/head/kgLM$1w$W.log 2>&1 || echo "kgLM$1w$W 失敗"
  done
}
fit() {  # $1＝模型名，其餘＝kg_lm3_train.py 參數；_test.npz 是最後才寫的檔，有它就代表練完了，跳過
  local T=$1; shift
  if [ -f $R/lm/${T}_test.npz ]; then echo "$T 已練完，跳過"; return; fi
  "$PY" -I -X utf8 experiments/kg_lm3_train.py --out_prefix $R/lm/$T --more $MORE --drop 0.1 "$@" > runs/lm/$T.log 2>&1
  echo "$T exit=$? $(date '+%T') $(grep -v Warning runs/lm/$T.log | head -n 1 | cut -c1-60) $(grep 'step [0-9,]* loss' runs/lm/$T.log | tail -n 1)"
}
for S in 41 42 43 44 45 46; do fit lm$S --seed $((S-41)) --steps 18000 --hid 768; post lm$S & done
wait
date '+%F %T 第四批重練結束'
