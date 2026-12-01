#!/usr/bin/env bash
# 層級一重現：從存好的成員分數檔重做最終上傳檔。只用 CPU，約 2 分半（RELEARN=0 時約 30 秒）。
# 前置：
#   1. 在專案根目錄執行（bash repro/level1.sh）。
#   2. 已建立 Python 3.12 環境並安裝 requirements.txt，python 指向該環境。
#   3. 層級一資料包已解到專案根目錄（會多出 runs/、submissions/ 底下的檔案）。
#   4. 官方新題測試包已解到 data/tests_1111/tests/（10 個檔）。
# 結束時用 sha256sum 核對三份輸出；三行都是 OK 就代表和當時上傳的檔案逐位元相同。
set -euo pipefail
PY="python -I -X utf8"
N24=runs/round6_1121/cline28/N24

echo "[0/5] 核對資料包"
sha256sum --quiet -c repro/level1_data.sha256

echo "[1/5] 新題快取（14,200 盤）"
$PY src/predict2.py --tests data/tests_1111/tests --cache_out data/cache/tests_1111

echo "[2/5] 第二十八版 N24：九組成員加權後的總分，直接做 P1（之後各步的參考檔）"
$PY experiments/variant_real.py --name v28N24 --groups "$(cat runs/groups_v28_N24.txt)" --z 0.3125 \
    --bp 0.7,0.5,60 --tk 0.198,0.140,0.123,0.127 --excl_groups "2,3,5|1,3" --out submissions/sub_1121_v28N24.csv

if [ "${RELEARN:-1}" = "1" ]; then
  echo "[3/5] 重學重排模型（每池自學、10 折、每折 5 個成員；約 2 分鐘），並和存檔比對內容"
  mkdir -p repro_out
  LTR_THREADS=1 $PY experiments/round6/cline28_ltr_cv.py --feat $N24/feat_N24.npz --model link --N 20 \
      --feats base,grp,fine,ctx --mode cond --ktrain 1 --kapply 1 --ens 5 --stdpool 1 --cv 1 --folds 10 --sim 0 \
      --saveown repro_out/ltr_own10_N24.npz --save repro_out/SSn_N24.npz > repro_out/cv_N24.log 2>&1
  tail -2 repro_out/cv_N24.log
  $PY repro/compare_npz.py repro_out/ltr_own10_N24.npz $N24/ltr_own10_N24.npz
else
  echo "[3/5] 跳過重學（RELEARN=0），直接用存好的重排模型"
fi

echo "[4/5] 兩路分數（基準路、重排路）＋O1＋E0＋HD＋P1，各半混合"
bash experiments/round11/hd_real.sh b05 -0.5

echo "[5/5] 加上 HYB 成分，寫出最終檔"
mkdir -p runs/round11_1124/hyb/real
$PY experiments/round11/hyb_real.py --w 0.12 --out runs/round11_1124/hyb/real/sub_hyb012.csv

echo "核對輸出"
sha256sum -c repro/level1.sha256
