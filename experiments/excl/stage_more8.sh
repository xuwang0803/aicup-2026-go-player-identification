#!/bin/bash
# 11/16 凌晨重開機後的接續排程（取代被中斷的 stage_more6.sh 第三批 B 與 stage_more7.sh）。每一步的輸出檔都在最後才寫，
# 所以這支可以重複執行：已完成的步驟會跳過，再重開機只要重新執行這支，就會從中斷的那一步接著跑。
# 1. 第三批 B 補抽：runs/kgtrain_more72s1_res 已救回前 N 盤（experiments/excl/salvage_more72.py），剩下的盤用 kg_trunk_train.py --skip N
#    抽到 runs/kgtrain_more72r_res；抽完核對兩段沒有重疊、合起來就是原本挑的 93,927 盤。
# 2. lm31～lm36：全部訓練資料、12,000 步、寬度 768、dropout 0.1（種子 0～5），每個做 PLDA（w3／w10）與正式分數檔（和 stage_more7.sh 相同）。
# 3. lm31Y：種子 0、15,000 步、寬度 768，看還能不能再練久。
cd .
PY="python"
R=runs
B1=$R/kgtrain_more72s1_res
B2=$R/kgtrain_more72r_res
date '+%F %T 開始'
[ -f $B1/meta.npz ] || { echo "$B1 沒有 meta.npz（先跑 salvage_more72.py），停止"; exit 1; }
SKIP=$("$PY" -I -X utf8 -c "import numpy as np; print(int(np.load('$B1/meta.npz')['salvaged_games']))")
if [ ! -f $B2/meta.npz ]; then
  rm -rf $B2
  date "+%F %T 第三批 B 補抽開始（跳過前 $SKIP 盤）"
  "$PY" -I -X utf8 experiments/kg_trunk_train.py --out_dir $B2 --players 7000 --games 32 --min_more 8 --stride 1 --k_from 7 --resid --workers 12 --bs 256 --seed 13 --skip $SKIP \
    --more_from $R/kgtrain_p3000g8s1_res/meta.npz,$R/kgtrain_p4000g8s1_res/meta.npz,$R/kgtrain_more16s1_res/meta.npz,$R/kgtrain_more40s1_res/meta.npz > runs/kgtrain_more72r_res.log 2>&1
  echo "補抽 exit=$? $(date '+%T')"; grep -v Warning runs/kgtrain_more72r_res.log | grep "跳過\|同一批\|完成："
fi
[ -f $B2/meta.npz ] || { echo "$B2 沒有 meta.npz，停止"; exit 1; }
"$PY" -I -X utf8 -c "
import numpy as np
m = np.load('$B2/meta.npz')
a, b, nb = np.unique(np.load('$B1/meta.npz')['row']), np.unique(m['row']), len(m['bad_rows'])
print(f'第三批 B：救回 {len(a):,} 盤＋補抽 {len(b):,} 盤（無法重播 {nb} 盤）＝{len(a) + len(b) + nb:,} 盤；重疊 {len(np.intersect1d(a, b))} 盤；救回段都在補抽段之前 {a.max() < b.min()}')
assert len(a) + len(b) + nb == 93927 and a.max() < b.min()
" || { echo "第三批 B 兩段核對沒過，停止"; exit 1; }
date '+%F %T 第三批結束'
MORE=$R/kgtrain_more16s1_res,$R/kgtrain_more40s1_res,$R/kgtrain_new48s1_res,$B1,$B2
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
for S in 31 32 33 34 35 36; do fit lm$S --seed $((S-31)) --steps 12000 --hid 768; post lm$S & done
wait
date '+%F %T 第三批重練結束'
fit lm31Y --seed 0 --steps 15000 --hid 768; post lm31Y
date '+%F %T 一萬五千步對照結束'
