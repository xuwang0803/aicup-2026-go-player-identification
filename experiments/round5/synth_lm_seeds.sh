#!/bin/bash
# synth（第五輪）：照 lm41～46 的原配方（experiments/kg_lm3_train.py，18,000 步、寬度 768、dropout 0.1、同樣九個額外資料夾，
# 和 experiments/excl/stage_more10.sh 相同）改用新的種子重練注意力模型，增加 LM 組裡「不同種子」的數量。
# 依據：runs/round5_1121/review_hardneg/swap_diversity_check.txt、swap_slope_check.txt（第二十六版 h 上、開發種子六個：
#   LM 組只留 3 個不同種子 −0.00073／−0.00187，只留 6 個不同種子 lm41～46 +0.00043，三到六個平均 +0.0017）。
# 每個種子 S：模型 ${PFX}S（_test.npz 已存在就跳過訓練）→ 八方向盤向量（lm_apply.py 方向 1～7 加原方向平均，同 stage_tta2b.sh）
#   → 自我測驗版 PLDA w3／w10（kgx_B_plda_tr.py，名稱 kgLMT8${PFX}S）→ 正式頭檔 w3／w10（kgx_B_prod_tr.py，存在 $O/head/，
#   由主對話用 cp -n 複製到 runs/head/；本程式不寫 runs/head）。
# EVAL=dev：最後用 experiments/round4/ft_eval_swap.py 在開發種子六個比「N12＝SEEDS 的 6 個模型換掉 lm31～36」和
#   「只留 lm41～46」（配對對照 --ref），並照下面事先登記的規則印判定。EVAL=acc：同一個比法改用驗收種子 11211～11216（只跑一次，
#   要先在實驗紀錄登記）。EVAL=0（預設）：不比。比較只在 SEEDS 剛好 6 個時能做。
# 事先登記的採用規則（11/21 10:5x 寫死，跑之前不改）：
#   開發種子：判法 B（平均 ≥ +0.001、六個種子都 > 0、進步單位 ≥ 27／36、每題 5 盤 ≥ −0.001）→ 過；
#     或低風險規則（只用在這個「同配方加種子」的改動）：平均 ≥ +0.0006、至少 5 個種子 > 0、進步單位 ≥ 24／36、每題 5 盤 ≥ −0.001，
#     而且對「只留 lm41～46」的配對平均 ≥ +0.0002 → 過；其餘 → 未過。
#   驗收種子：平均 ≥ +0.0003、至少 4 個種子 > 0 → 驗收過。
# 用法（Git Bash）：
#   SEEDS="6 7 8 9 10 11" EVAL=dev bash experiments/round5/synth_lm_seeds.sh >> runs/round5_1121/synth/stage_seeds.log 2>&1
#   DRY=1 SEEDS="6 7 8 9 10 11" EVAL=dev bash experiments/round5/synth_lm_seeds.sh   # 只印出要跑的指令，不執行
#   EXTRA 非空時改用 experiments/round5/hardneg_lm5_train.py（例如配方 A：EXTRA="--lvm 0.05,0.025"）；預設空白＝原配方。
# 時間（實測換算）：顯示卡每個種子約 21～24 分（lm41 全程 21.3 分）＋八方向約 1.5 分；CPU 每個種子 PLDA 約 1.5 分、正式頭檔約 2 分；
#   EVAL 約 12 分（兩個設定、六個種子；review_hardneg 的同類比較 650～692 秒）。
# 前提：顯示卡沒有其他長訓練，可用記憶體 ≥ 18 GB；不要和 ft_eval_swap、v24_add 這類大工作同時跑。
set -u
cd .
PY="python"
R=runs
O=$R/round5_1121/synth/lm
H=$O/head
E=experiments/round5
PFX=${PFX:-lmR}
EXTRA=${EXTRA:-}
DRY=${DRY:-0}
EVAL=${EVAL:-0}
: "${SEEDS:?要給 SEEDS，例如 SEEDS=\"6 7 8 9 10 11\"}"
MORE=$R/kgtrain_more16s1_res,$R/kgtrain_more40s1_res,$R/kgtrain_new48s1_res,$R/kgtrain_more72s1_res,$R/kgtrain_more72r_res,$R/kgtrain_more120c0_res,$R/kgtrain_more120c1_res,$R/kgtrain_more120c2_res,$R/kgtrain_more120c3_res
LOW="\"$PY\" -I -X utf8 $E/hardneg_lowrun.py"
mkdir -p $O $H

x() {  # 執行一行指令字串；DRY=1 時只印出
  if [ "$DRY" = "1" ]; then echo "  [DRY] $1"; return 0; fi
  eval "$1"
}

date "+%F %T 開始：SEEDS=$SEEDS PFX=$PFX EXTRA=${EXTRA:-（原配方）} EVAL=$EVAL DRY=$DRY"
for S in $SEEDS; do
  N=$PFX$S
  if [ ! -f $O/${N}_test.npz ]; then
    date "+%F %T $N 開始訓練（種子 $S）"
    if [ -z "$EXTRA" ]; then
      x "\"$PY\" -I -X utf8 experiments/kg_lm3_train.py --out_prefix $O/$N --more $MORE --drop 0.1 --seed $S --steps 18000 --hid 768 > $O/$N.log 2>&1" || { date "+%F %T $N 訓練失敗"; exit 1; }
    else
      x "\"$PY\" -I -X utf8 $E/hardneg_lm5_train.py --out_prefix $O/$N --more $MORE --drop 0.1 --seed $S --steps 18000 --hid 768 $EXTRA --gate 6000:0.25 > $O/$N.log 2>&1" || { date "+%F %T $N 訓練失敗或停損"; exit 1; }
    fi
    if [ "$DRY" != "1" ]; then
      [ -f $O/${N}_test.npz ] || { date "+%F %T $N 沒有產生 _test.npz"; exit 1; }
      grep -v Warning $O/$N.log | grep "訓練玩家\|step 6,000\|step 18,000\|全部耗時" | cut -c1-160
    fi
  fi
  for G in 1 2 3 4 5 6 7; do
    [ -f $O/${N}_s${G}_test.npz ] || x "\"$PY\" -I -X utf8 experiments/lm_apply.py --model $O/$N --feat_prefix $R/tta_full/kg_r1d_res_s$G --out $O/${N}_s${G}_test.npz > $O/lm_apply_${N}_s$G.log 2>&1" || { echo "$N lm_apply 方向 $G 失敗"; exit 1; }
  done
  if [ ! -f $O/${N}T8_test.npz ]; then
    if [ "$DRY" = "1" ]; then echo "  [DRY] 八方向平均 → $O/${N}T8_test.npz"; else
    "$PY" -I -X utf8 - "$O" "$N" <<'PYEOF' || { echo "$N 八方向平均失敗"; exit 1; }
import sys
import numpy as np
O, name = sys.argv[1:3]
a = np.load(f'{O}/{name}_test.npz')
s = a['sums'][:, 0, :].copy()
for g in range(1, 8):
    b = np.load(f'{O}/{name}_s{g}_test.npz')
    assert (a['key'] == b['key']).all() and (a['cnt'] == b['cnt']).all() and a['sums'].shape == b['sums'].shape, '盤的順序或形狀對不上'
    s += b['sums'][:, 0, :]
out = a['sums'].copy()
out[:, 0, :] = s / 8
np.savez(f'{O}/{name}T8_test.npz', sums=out, cnt=a['cnt'], key=a['key'], src=np.array('八方向平均：' + str(a['src']) + ' ＋ g=1～7'))
print(f'  {name} 八方向版已存 {out.shape}', flush=True)
PYEOF
    fi
  fi
  [ -f $O/kgx_B_pldatr_${N}T8_w10.npz ] || x "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $LOW experiments/kgx_B_plda_tr.py --feat $O/${N}T8_test.npz --layer lm --train $O/${N}_train.npz --alpha 0.3 --w 3,10 --name kgLMT8$N --out_prefix $O/kgx_B_pldatr_${N}T8 > $O/pldatr_${N}T8.log 2>&1" || { echo "$N PLDA 失敗"; exit 1; }
  for W in 3 10; do
    [ -f $H/kgLMT8${N}w$W.npz ] || x "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $LOW experiments/kgx_B_prod_tr.py --feat $O/${N}T8_test.npz --layer lm --train $O/${N}_train.npz --alpha 0.3 --w $W --out $H/kgLMT8${N}w$W.npz > $H/kgLMT8${N}w$W.log 2>&1" || { echo "$N 正式頭檔 w$W 失敗"; exit 1; }
  done
  # 八方向單獨分數（w3、w10）；lm41～46 是 0.6112～0.6205，低於 0.600 代表訓練可能出錯，要停下來查
  [ "$DRY" = "1" ] || echo "$(date +%T) $N 八方向單獨：$(grep -h '單獨' $O/pldatr_${N}T8.log | sed -E 's/.*訓練集權重 (w [0-9]+)）單獨 ([0-9.]+).*/\1 \2/' | tr '\n' ' ')"
done
date "+%F %T 訓練與後處理結束"

[ "$EVAL" = "0" ] && exit 0
set -- $SEEDS
[ $# -eq 6 ] || { echo "EVAL 需要剛好 6 個種子（現在 $#）"; exit 1; }
case $EVAL in
  dev) SD=777,99,4242,2024,31337,8888;;
  acc) SD=11211,11212,11213,11214,11215,11216;;
  *) echo "EVAL 只能是 0、dev、acc"; exit 1;;
esac
SPEC=""; i=1
for S in $SEEDS; do
  for W in 3 10; do SPEC="$SPEC,kgLMT8lm3${i}w$W=$O/kgx_B_pldatr_$PFX${S}T8_w$W.npz:kgLMT8$PFX${S}w$W"; done
  i=$((i+1))
done
SPEC=${SPEC#,}
echo "$SPEC" > $O/swap_spec_N12_$PFX.txt
REF=$(cat $R/round5_1121/review_hardneg/swap_spec_only41.txt)
OUT=$O/eval_${EVAL}_N12_$PFX.txt
date "+%F %T 合併擬真比較開始（種子 $SD；結果 $OUT）"
x "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \"$PY\" -I -X utf8 experiments/round4/ft_eval_swap.py --seeds $SD --swap \"N12|$SPEC\" --swap \"只留lm41～46|$REF\" --ref 只留lm41～46 2>&1 | grep -v Warning > $OUT" || { echo "比較失敗"; exit 1; }
[ "$DRY" = "1" ] && exit 0
grep -h "T_k\|個種子：平均\|判法" $OUT
"$PY" -I -X utf8 - "$OUT" "$EVAL" <<'PYEOF'
import re
import sys
path, mode = sys.argv[1:3]
txt = open(path, encoding='utf-8').read()
def seeds_of(label):  # 每個種子的差：「  N12（種子 777）：擬真 0.8069 差 +0.0012（」
    return [float(v) for v in re.findall(r'^  ' + re.escape(label) + r'（種子 \d+）：擬真 [0-9.]+ 差 ([+-][0-9.]+)', txt, re.M)]
def summary(label):  # 「N12，6 個種子：平均 +0.00043（…）；最低種子 …；k=1／2／3／5 平均 a／b／c／d；進步單位 21／36；」
    m = re.search(r'^' + re.escape(label) + r'，6 個種子：平均 ([+-][0-9.]+).*?k=1／2／3／5 平均 ([^；]+)；進步單位 (\d+)／36', txt, re.M)
    assert m, f'{label} 的合計行沒有讀到'
    return float(m.group(1)), [float(v) for v in m.group(2).split('／')], int(m.group(3))
mean, pk, units = summary('N12')
per = seeds_of('N12')
assert len(per) == 6, f'N12 每個種子的行只讀到 {len(per)} 行'
pos = sum(v > 0 for v in per)
if mode == 'dev':
    pmean, _, _ = summary('N12 對「只留lm41～46」')
    okB = mean >= 0.001 and pos == 6 and units >= 27 and pk[-1] >= -0.001
    okL = mean >= 0.0006 and pos >= 5 and units >= 24 and pk[-1] >= -0.001 and pmean >= 0.0002
    verdict = '過（判法 B）' if okB else ('過（低風險規則）' if okL else '未過')
    print(f'事先登記規則：N12 平均 {mean:+.5f}、正的種子 {pos}／6、進步單位 {units}／36、每題 5 盤 {pk[-1]:+.4f}、'
          f'對只留 lm41～46 配對 {pmean:+.5f} → 開發種子判定：{verdict}', flush=True)
else:
    ok = mean >= 0.0003 and pos >= 4
    print(f'事先登記規則：N12 驗收平均 {mean:+.5f}、正的種子 {pos}／6 → 驗收判定：{"驗收過" if ok else "驗收未過"}', flush=True)
PYEOF
date "+%F %T 結束"
