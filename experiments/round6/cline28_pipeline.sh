#!/bin/bash
# cline28（第六輪，11/21）：第四輪 C 線「每池自學重排」用第二十七版的同一配方，以各半混合疊到第二十八版，做出第二十八版 b。
# 步驟（每步的程式都在 experiments/round6/ 或沿用既有程式，原檔一律不動）：
#   0. 從分組檔（GFILE）第 8 組讀 LM 組成員，推出自我測驗那一邊的成員清單（lmset），並確認 runs/head/ 有每個成員的正式頭檔。
#   1. 特徵檔：cline28_ltr_data.py（ltr_data.py 的複本，LM 組照清單重算；核對分組檔與 T_k 和正式檔是同一個基準）。
#   2. 每池成員：cline28_ltr_cv.py（ltr_review_cv.py 的複本）用第二十七版的同一配方重學：
#      --model link --N 20 --feats base,grp,fine,ctx --mode cond --ktrain 1 --kapply 1 --ens 5 --stdpool 1 --cv 1 --folds 10 --sim 0 --saveown，
#      LTR_THREADS=1（第二十七版的成員就是 1 執行緒學的，兩次學出來逐位元相同）。另存 SS'（--save）給步驟 3。
#   3. （EVAL=dev）cline28_eval.py：開發種子六個，量完整重排與各半混合對新基準的擬真（E1、E1b），約 7 分。
#   4. 兩版 P1 排序分數：experiments/round5/ltr_real_dump.py（不改）。--zero 1 要逐列重現第二十八版正式檔（REF），T_k＝TK；
#      重排版用步驟 2 印的「新版 T_k」（第二十七版就是這樣用 0.196／0.140／0.123／0.125）。LTR_THREADS=2（同第二十七版 b 的做法）。
#   5. 各半混合：cline28_mix.py（build_mix.py 的參數化複本，α 0.730、w 0.5 不重調）；獨立核對與期望分數：cline28_verify.py（E2、E3）。
#   6. MODE=regress：所有中間檔與兩個提交檔對原檔的 SHA-256；MODE=new：照事先登記的門檻印判定。
# 參數（環境變數）：
#   MODE=regress｜new（必填）。regress＝TAG v26h、GFILE runs/groups_v26h.txt、TK 0.198,0.140,0.123,0.125、REF submissions/sub_1117_v26h.csv，
#     要逐位元重現第二十七版（runs/round4_1120/綜合/sub_ltr_own10.csv）與第二十七版 b（runs/round5_1121/mix/sub_v27b_mix.csv）；
#     REGRESS_EVAL=1 時另跑步驟 3，重排那幾行要和 runs/round4_1120/綜合/own10_dev6.log 逐字相同。
#   new：TAG（例如 N18）、GFILE（第二十八版正式檔用的分組檔）、TK（第二十八版正式檔用的 P1 T_k，小數 3 位、逗號分隔）、
#     REF（第二十八版正式提交檔）都要給；一定跑步驟 3（E1、E1b）。同一個 TAG 不准換參數重跑（params.txt）；
#     跑過的 TAG 記在 runs/round6_1121/cline28/new_runs.txt（第二十八版 b 只對最終的 LM 組做）。
#   ALPHA（0.730）、WN（0.5）：事先登記，new 模式不准改。MINFREE_GB（預設 3）：每支 Python 開始前要有的可用記憶體。
#   驗收種子 11221～11226 登記給第二十八版 b，但不在流程裡、建議不跑（要跑就手動 cline28_eval.py --accept 1，只准一次）。
#   DRY=1：只做步驟 0（純 bash）並印出其餘指令，不執行任何 Python。
# 資源（判斷，依第四、五輪的 log）：只用 CPU、記憶體高峰約 1.5 GB；EVAL=0 約 5 分，EVAL=dev 約 12 分。
#   每支 Python 開始前檢查：沒有 LM 訓練（kg_lm3_train、hardneg_lm5_train、synth_lm_seeds、lm_apply、famseed）在跑，可用記憶體 ≥ MINFREE_GB。
# 輸出都在 runs/round6_1121/cline28/$TAG/；不寫 submissions/、runs/head/、實驗紀錄。
# 用法（Git Bash）：
#   DRY=1 MODE=regress bash experiments/round6/cline28_pipeline.sh
#   MODE=regress REGRESS_EVAL=1 bash experiments/round6/cline28_pipeline.sh > runs/round6_1121/cline28/regress.log 2>&1
#   MODE=new TAG=N18 GFILE=runs/groups_v28_N18.txt TK=a,b,c,d REF=submissions/<第二十八版>.csv \
#     bash experiments/round6/cline28_pipeline.sh > runs/round6_1121/cline28/N18_run.log 2>&1
set -u
cd . || exit 1
PY="python"
R=runs
E6=experiments/round6
MODE=${MODE:?要給 MODE=regress 或 MODE=new}
DRY=${DRY:-0}
ALPHA=${ALPHA:-0.730}
WN=${WN:-0.5}
MINFREE_GB=${MINFREE_GB:-3}
BUSY_PAT=${BUSY_PAT:-'kg_lm3_train|hardneg_lm5_train|synth_lm_seeds|lm_apply\.py|famseed'}
FAIL=0

die() { echo "$(date '+%F %T') 停止：$*"; exit 1; }
x() {  # 執行一行指令字串；DRY=1 時只印出
  if [ "$DRY" = "1" ]; then echo "  [DRY] $1"; return 0; fi
  eval "$1"
}
guard() {  # 每支 Python 開始前：沒有 LM 訓練在跑、可用記憶體夠
  [ "$DRY" = "1" ] && return 0
  local busy free
  busy=$(powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.ProcessId -ne \$PID -and \$_.CommandLine -match '$BUSY_PAT' }).Count" | tr -d '\r')
  free=$(powershell.exe -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1048576)" | tr -d '\r')
  [ "$busy" = "0" ] || die "有 LM 訓練或其後處理在跑（符合「$BUSY_PAT」的行程 $busy 個），不能同時跑"
  [ "$free" -ge "$MINFREE_GB" ] || die "可用記憶體 $free GB，低於 $MINFREE_GB GB"
  echo "$(date '+%T') 資源檢查：沒有 LM 訓練行程、可用記憶體 $free GB"
}

if [ "$MODE" = regress ]; then
  TAG=v26h; GFILE=$R/groups_v26h.txt; TK=0.198,0.140,0.123,0.125; REF=submissions/sub_1117_v26h.csv
  EVAL=0; [ "${REGRESS_EVAL:-0}" = "1" ] && EVAL=dev
elif [ "$MODE" = new ]; then
  : "${TAG:?要給 TAG}" "${GFILE:?要給 GFILE}" "${TK:?要給 TK}" "${REF:?要給 REF}"
  [ "$TAG" != v26h ] || die "new 模式不能用 v26h 這個名稱"
  echo "$TK" | grep -Eq '^0\.[0-9]{3},0\.[0-9]{3},0\.[0-9]{3},0\.[0-9]{3}$' || die "TK 要寫成小數 3 位、逗號分隔，例如 0.198,0.140,0.123,0.125"
  [ "$ALPHA" = "0.730" ] && [ "$WN" = "0.5" ] || die "new 模式的 α、w 事先登記為 0.730、0.5，不准改"
  EVAL=dev  # 判定要用 E1、E1b，new 模式一定跑開發種子；驗收種子 11221～11226 不在流程裡（建議不跑）
else
  die "MODE 只能是 regress 或 new"
fi
O=$R/round6_1121/cline28/$TAG
mkdir -p "$O"
[ -f "$GFILE" ] || die "找不到分組檔 $GFILE"
[ -f "$REF" ] || die "找不到第二十八版正式檔 $REF"
date "+%F %T 開始：MODE=$MODE TAG=$TAG EVAL=$EVAL α=$ALPHA w=$WN DRY=$DRY；輸出 $O"
if [ "$MODE" = new ]; then  # 同一個 LM 組不准換參數重跑（同參數重跑是同樣的確定性計算，允許）
  PRM="GFILE=$GFILE TK=$TK REF=$REF ALPHA=$ALPHA WN=$WN"
  [ -f "$O/params.txt" ] && [ "$(cat "$O/params.txt")" != "$PRM" ] && die "$TAG 之前用別的參數跑過（$O/params.txt），不准換參數重跑"
  if [ "$DRY" != "1" ]; then
    echo "$PRM" > "$O/params.txt"
    echo "$(date '+%F %T') $TAG $PRM" >> "$R/round6_1121/cline28/new_runs.txt"
    echo "到目前為止 new 模式跑過的 LM 組：$(cut -d' ' -f3 "$R/round6_1121/cline28/new_runs.txt" | sort -u | tr '\n' ' ')（第二十八版 b 只對最終的 LM 組做）"
  fi
fi

# ── 步驟 0：LM 組成員清單（純 bash）──
[ -f runs/levers_night_1117/local/comp_v26d.npz ] \
  || die "暫存區的 comp_v26d.npz（vlib.V26D，細成分）不見了，特徵檔做不出來"
LMF=$O/lmset_$TAG.txt
LMG=$(tr -d '\r' < "$GFILE" | tr ';' '\n' | sed -n '8p')
[ "${LMG%%:*}" = "75" ] || die "分組檔第 8 組（LM）的 γ 不是 75：「${LMG%%:*}」"
: > "$LMF.tmp"
NMISS=0
for nm in $(echo "${LMG#*:}" | tr ',' ' '); do
  case "$nm" in kgLMT8*w3|kgLMT8*w10) ;; *) die "LM 組成員名稱不是 kgLMT8<模型>w3／w10：$nm";; esac
  W=${nm##*w}; m=${nm#kgLMT8}; m=${m%w$W}
  pa=$R/round5_1121/synth/lm/kgx_B_pldatr_${m}T8_w$W.npz
  pb=$R/tta_full/kgx_B_pldatr_${m}T8_w$W.npz
  if [ -f "$pa" ] && [ -f "$pb" ]; then die "$nm 的自我測驗檔兩處都有，不知道用哪個"
  elif [ -f "$pb" ]; then echo "tta_full/kgx_B_pldatr_${m}T8_w$W.npz:$nm" >> "$LMF.tmp"
  elif [ -f "$pa" ]; then echo "$pa:$nm" >> "$LMF.tmp"
  else echo "$pa:$nm" >> "$LMF.tmp"; echo "  缺 $nm 的自我測驗檔（$pa）"; NMISS=$((NMISS+1))
  fi
  [ -f "$R/head/$nm.npz" ] || { echo "  缺正式頭檔 runs/head/$nm.npz（要先用 cp -n 從 runs/round5_1121/synth/lm/head/ 複製）"; NMISS=$((NMISS+1)); }
done
mv "$LMF.tmp" "$LMF"
echo "LM 組 $(wc -l < "$LMF") 個成員（不同的 $(sed 's/.*://' "$LMF" | sort -u | wc -l) 個；kgLMT8lmR $(grep -c ':kgLMT8lmR' "$LMF") 個、kgLMT8lm3 $(grep -c ':kgLMT8lm3' "$LMF") 個）→ $LMF"
if [ "$NMISS" -gt 0 ]; then
  [ "$DRY" = "1" ] && echo "  [DRY] 缺 $NMISS 個檔，正式跑會在這裡停" || die "缺 $NMISS 個檔"
fi
if [ "$MODE" = regress ]; then
  diff --strip-trailing-cr -q "$LMF" "$R/round5_1121/synth/lmset_orig24.txt" > /dev/null \
    && echo "  一致：推出的清單＝runs/round5_1121/synth/lmset_orig24.txt" || { echo "  不一致：推出的清單和 lmset_orig24.txt 不同"; FAIL=1; }
fi

# ── 步驟 1：特徵檔 ──
date "+%F %T 步驟 1：特徵檔"
guard
x "\"$PY\" -I -X utf8 $E6/cline28_ltr_data.py --lmset @$LMF --groups $GFILE --tk_expect $TK --out $O/feat_$TAG.npz > $O/data_$TAG.log 2>&1" \
  || die "特徵檔失敗（看 $O/data_$TAG.log）"

# ── 步驟 2：每池成員（第二十七版的同一配方）──
date "+%F %T 步驟 2：每池自學成員"
guard
x "LTR_THREADS=1 \"$PY\" -I -X utf8 $E6/cline28_ltr_cv.py --feat $O/feat_$TAG.npz --model link --N 20 --feats base,grp,fine,ctx --mode cond --ktrain 1 --kapply 1 --ens 5 --stdpool 1 --cv 1 --folds 10 --sim 0 --saveown $O/ltr_own10_$TAG.npz --save $O/SSn_$TAG.npz > $O/cv_$TAG.log 2>&1" \
  || die "重學失敗（看 $O/cv_$TAG.log）"
if [ "$DRY" = "1" ]; then
  TKR="<步驟 2 印的新版 T_k>"
else
  LTK=$(grep -h "新版 T_k" "$O/cv_$TAG.log" | tr -d '\r')
  TKR=$(echo "$LTK" | sed -E 's/.*新版 T_k ([0-9.]+)／([0-9.]+)／([0-9.]+)／([0-9.]+)；.*/\1,\2,\3,\4/')
  echo "$TKR" | grep -Eq '^0\.[0-9]{3},0\.[0-9]{3},0\.[0-9]{3},0\.[0-9]{3}$' || die "從 $O/cv_$TAG.log 讀不到新版 T_k"
  echo "  $LTK → 重排版 P1 用 T_k $TKR"
  if [ "$MODE" = regress ]; then
    [ "$TKR" = "0.196,0.140,0.123,0.125" ] && echo "$LTK" | grep -q "SS' 核對和 3834.335139" \
      && echo "  一致：新版 T_k 與 SS' 核對和＝第二十七版（驗收/final_retrain.log）" || { echo "  不一致：新版 T_k 或 SS' 核對和"; FAIL=1; }
  fi
fi

# ── 步驟 3：開發種子證據（E1、E1b）──
if [ "$EVAL" = dev ]; then
  date "+%F %T 步驟 3：開發種子擬真（E1、E1b）"
  guard
  x "LTR_THREADS=1 \"$PY\" -I -X utf8 $E6/cline28_eval.py --feat $O/feat_$TAG.npz --ssn $O/SSn_$TAG.npz --own $O/ltr_own10_$TAG.npz --alpha $ALPHA --w $WN > $O/eval_dev_$TAG.log 2>&1" \
    || die "擬真失敗（看 $O/eval_dev_$TAG.log）"
fi

# ── 步驟 4：兩版的 P1 排序分數（真正新題）──
date "+%F %T 步驟 4：真正新題的兩版 P1 分數"
guard
x "LTR_THREADS=2 \"$PY\" -I -X utf8 experiments/round5/ltr_real_dump.py --zero 1 --groups $GFILE --tk $TK --ref $REF --feat $O/feat_$TAG.npz --out $O/zero_$TAG.csv > $O/dump_zero_$TAG.log 2>&1" \
  || die "基準沒有逐列重現 $REF（看 $O/dump_zero_$TAG.log）"
x "LTR_THREADS=2 \"$PY\" -I -X utf8 experiments/round5/ltr_real_dump.py --model $O/ltr_own10_$TAG.npz --tk $TKR --groups $GFILE --ref $REF --feat $O/feat_$TAG.npz --out $O/rr_$TAG.csv > $O/dump_rr_$TAG.log 2>&1" \
  || die "重排版失敗（看 $O/dump_rr_$TAG.log）"

# ── 步驟 5：各半混合與獨立核對 ──
date "+%F %T 步驟 5：各半混合與獨立核對"
x "\"$PY\" -I -X utf8 $E6/cline28_mix.py --zero $O/zero_$TAG.csv.npz --rr $O/rr_$TAG.csv.npz --ref $REF --alpha $ALPHA --w $WN --out $O/sub_${TAG}b_mix.csv > $O/mix_$TAG.log 2>&1" \
  || die "混合失敗（看 $O/mix_$TAG.log）"
x "\"$PY\" -I -X utf8 $E6/cline28_verify.py --zero $O/zero_$TAG.csv.npz --rr $O/rr_$TAG.csv.npz --mix $O/sub_${TAG}b_mix.csv --base $REF --rrcsv $O/rr_$TAG.csv --alpha $ALPHA --w $WN > $O/verify_$TAG.log 2>&1" \
  || die "獨立核對沒過（看 $O/verify_$TAG.log）"
[ "$DRY" = "1" ] && { date "+%F %T DRY 結束"; exit 0; }

# ── 步驟 6：回歸核對或判定 ──
chk() {  # 檔案 預期SHA-256 說明 hard|soft
  local h; h=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$h" = "$2" ]; then echo "  一致：$3"; else echo "  不一致（$4）：$3；實際 $h"; [ "$4" = hard ] && FAIL=1; fi
}
has() {  # 檔案 字串（必須出現）
  tr -d '\r' < "$1" | grep -qF -- "$2" && echo "  一致：$(basename "$1") 有「$2」" || { echo "  不一致：$(basename "$1") 沒有「$2」"; FAIL=1; }
}
same() {  # 說明 grep樣式 參考檔 新檔 [-m1]：去掉 CR 與［秒］後逐字比
  local A B M=${5:-}
  A=$(tr -d '\r' < "$3" | grep $M -- "$2" | sed -E 's/［[0-9]+ 秒］$//'); B=$(tr -d '\r' < "$4" | grep $M -- "$2" | sed -E 's/［[0-9]+ 秒］$//')
  if [ -n "$A" ] && [ "$A" = "$B" ]; then echo "  一致：$1"; else echo "  不一致：$1"; FAIL=1; fi
}
if [ "$MODE" = regress ]; then
  date "+%F %T 步驟 6：回歸核對"
  chk "$O/feat_v26h.npz" 2f70710d0d31d91e7d23ee098c1fb7619b54822d8c7c592dfbf1bf18466fed10 "特徵檔＝runs/round4_1120/C/feat_v26h.npz" hard
  chk "$O/ltr_own10_v26h.npz" 14f2dd2c0f72a658d036397b0ce2b663715f66b8a81cef786b3c828a594a2202 "每池成員＝runs/round4_1120/驗收/ltr_own10_final.npz" hard
  chk "$O/SSn_v26h.npz" 25eaccd17a55d68f2bdad008aaa8cddc4d8698e35b5dbd38130aefe657961982 "SS'＝runs/round4_1120/C_review/SSn_cv10.npz" soft
  chk "$O/zero_v26h.csv" c36ee04e25f1e01bb7b79dbb8cbe116b9ea0863a287f47b72a2a777bedf1ae03 "基準 csv＝submissions/sub_1117_v26h.csv" soft
  chk "$O/zero_v26h.csv.npz" cc51627020e3bb9cb227fd9203012fdd5619fb380c63af41e7fb4909c34a020d "基準 P1 分數＝runs/round5_1121/mix/x_v26h.npz" soft
  chk "$O/rr_v26h.csv" fdf7bce809c0d74edc1f07c216d3e83e9861562daff1e9540628410599fb5339 "完整重排＝第二十七版 runs/round4_1120/綜合/sub_ltr_own10.csv" hard
  chk "$O/rr_v26h.csv.npz" 5476dc7d909b899a59b6af0e8da84719b4cd346626e859548fe2f5920c6c56eb "重排 P1 分數＝runs/round5_1121/mix/x_v27.npz" soft
  chk "$O/sub_v26hb_mix.csv" c639cd4b724d89ee17aac46fb62379884107c517935868a1b46eb55470f60e42 "各半混合＝第二十七版 b runs/round5_1121/mix/sub_v27b_mix.csv" hard
  V=$O/verify_v26h.log
  has "$V" "public：第一名和基準不同 5 題"
  has "$V" "、和完整重排版不同 5 題；前五名和基準不同 59 題；完整重排版第一名和基準不同 9 題"
  has "$V" "private：第一名和基準不同 3 題"
  has "$V" "、和完整重排版不同 5 題；前五名和基準不同 76 題；完整重排版第一名和基準不同 8 題"
  has "$V" "public｜用基準的機率：完整重排 -0.00039，各半混合 -0.00012"
  has "$V" "public｜用重排的機率：完整重排 +0.00046，各半混合 +0.00039"
  has "$V" "public｜用各半的機率：完整重排 +0.00003，各半混合 +0.00013"
  has "$V" "private｜用基準的機率：完整重排 -0.00116，各半混合 -0.00026"
  has "$V" "private｜用重排的機率：完整重排 +0.00103，各半混合 +0.00070"
  has "$V" "private｜用各半的機率：完整重排 -0.00006，各半混合 +0.00022"
  has "$O/dump_zero_v26h.log" "逐列相同：True"
  if [ "$EVAL" = dev ]; then
    D6=$R/round4_1120/綜合/own10_dev6.log; EV=$O/eval_dev_v26h.log
    same "六個開發種子的重排行＝own10_dev6.log" "｜重排（種子" "$D6" "$EV"
    same "合計行＝own10_dev6.log" "^合計 6 個種子" "$D6" "$EV" -m1
    same "候選叢集標準誤＝own10_dev6.log" "候選叢集標準誤" "$D6" "$EV" -m1
    same "判法行＝own10_dev6.log" "判法 A" "$D6" "$EV" -m1
  fi
  [ "$FAIL" = "0" ] && echo "回歸核對：全部一致（硬性項目）" || echo "回歸核對：有不一致，看上面「不一致」的行"
  exit $FAIL
fi

date "+%F %T 步驟 6：第二十八版 b 判定（$TAG）"
OK=1
for pat in "^E1（" "^E1b（"; do
  L=$( [ -f "$O/eval_dev_$TAG.log" ] && tr -d '\r' < "$O/eval_dev_$TAG.log" | grep -- "$pat" )
  if [ -z "$L" ]; then echo "  沒有 ${pat#^} 的結果（EVAL=dev 沒跑），不能判定"; OK=0
  else echo "  $L"; echo "$L" | grep -q "→ 過$" || OK=0; fi
done
for pat in "^E2（" "^E3 "; do
  L=$(tr -d '\r' < "$O/verify_$TAG.log" | grep -- "$pat")
  echo "  $L"; echo "$L" | grep -q "→ 過$" || OK=0
done
F=$O/sub_${TAG}b_mix.csv
echo "  第二十八版 b 檔案 $F：SHA-256 $(sha256sum "$F" | cut -d' ' -f1)，$(wc -c < "$F") 位元組，$(wc -l < "$F") 行"
if [ "$OK" = "1" ]; then
  echo "判定：E1、E1b、E2、E3 都過 → 第二十八版 b 取代第二十八版當最終候選（上傳仍要使用者授權；Public 讀數預期比第二十八版低約 0.0005～0.002，換回線照舊 0.9020）"
else
  echo "判定：有門檻沒過 → 維持第二十八版（$REF），第二十八版 b 不用"
fi
date "+%F %T 結束"
