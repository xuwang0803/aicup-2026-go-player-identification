#!/bin/bash
# 第二十六版 f：方向平均版（8 方向 T8 或兩方向 T2）的正式頭檔 → 分組檔 → variant_real → verify_fusion → 上傳副本。
# 權重與互斥重排設定都沿用第二十六版 e，只把成員換成方向平均版：
#   PB 組＝1 段 5 層的 10 個（5 級的 6 個沒有轉向資料，不動）；LM 組＝24 個注意力模型頭。
# 正式頭檔的設定和原版相同（kgx_B_prod_tr.py，alpha 0.3、w3／w10、訓練集特徵檔不變），只換 --feat。
# 用法：bash experiments/excl/stage_v26f.sh <PB|LM|PBLM> <T8|T2> <T_k 四個值，逗號分隔，取 v24_add 該設定印出的 T_k>
set -e
cd .
PY="python"
V=$1; D=$2; TK=$3
[ -n "$TK" ] || { echo "用法：bash experiments/excl/stage_v26f.sh <PB|LM|PBLM> <T8|T2> <T_k>"; exit 1; }
T=runs/tta_full
R=runs
H=runs/head
date '+%F %T 第二十六版 f 開始（'"$V $D"'，T_k '"$TK"'）'
prod() {  # $1＝--feat、$2＝--layer、$3＝--train、$4＝頭檔名稱（不含 w3／w10）
  for W in 3 10; do
    [ -f $H/$4w$W.npz ] || OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -X utf8 experiments/kgx_B_prod_tr.py --feat $1 --layer $2 --train $3 --alpha 0.3 --w $W --out $H/$4w$W.npz > $H/$4w$W.log 2>&1
  done
}
G=$(cat runs/groups_v26e.txt)
if [[ $V == *LM* ]]; then
  set -- lm31 lm32 lm33 lm34 lm35 lm36 lm41 lm42 lm43 lm44 lm45 lm46
  while [ $# -gt 0 ]; do
    for M in "${@:1:3}"; do prod $T/${M}${D}_test.npz lm runs/lm/${M}_train.npz kgLM${D}$M & done; wait
    shift $(( $# < 3 ? $# : 3 ))
  done
  G=$(echo "$G" | sed -E "s/kgLM(lm[0-9]+)w/kgLM${D}\1w/g")
fi
if [[ $V == *PB* ]]; then
  prod $T/gamefeat_res${D}_trunkfinal.npz trunkfinal $R/kgx_B_trainfeat_r1d_res_s1.npz kgTS${D}F &
  prod $T/gamefeat_res${D}_b5.npz trunk_after_block5 $R/kgx_B_trainfeat_r1d_res_s1.npz kgTS${D}5 &
  prod $T/gamefeat_res${D}_b11.npz trunk_after_block11 $R/kgx_B_trainfeat_r1d_res_s1.npz kgTS${D}11 &
  wait
  prod $T/gamefeat_res${D}_b8.npz trunk_after_block8 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz kgTS${D}8 &
  prod $T/gamefeat_res${D}_b14.npz trunk_after_block14 $R/kgx_B_trainfeat_r1d_res_b8b14_s1.npz kgTS${D}14 &
  wait
  G=$(echo "$G" | sed -E "s/kgTS(F|5|11|8|14)w/kgTS${D}\1w/g")
fi
echo "$G" > runs/groups_v26f.txt
date '+%F %T 正式頭檔完成'
# 新頭檔和原版的一致程度（public 池分數的相關係數、第一名相同的題數比例），抓特徵檔接錯這類大錯
"$PY" -I -X utf8 -c "
import numpy as np
old = open('runs/groups_v26e.txt', encoding='utf8').read().replace(';', ',').replace(':', ',').split(',')
new = open('runs/groups_v26f.txt', encoding='utf8').read().replace(';', ',').replace(':', ',').split(',')
for o, n in zip(old, new):
    if o == n: continue
    a = np.load('runs/head/' + o.strip() + '.npz'); b = np.load('runs/head/' + n.strip() + '.npz')
    assert str(a['feat']) != str(b['feat']) and (a['q_public'] == b['q_public']).all() and (a['c_public'] == b['c_public']).all()
    r = np.corrcoef(a['S_public'].ravel(), b['S_public'].ravel())[0, 1]
    t = (a['S_public'].argmax(1) == b['S_public'].argmax(1)).mean()
    print(f'{n.strip()}：和 {o.strip()} 的相關 {r:.4f}、第一名相同 {t:.3f}（新特徵 {b[\"feat\"]}）')
"
"$PY" -I -X utf8 experiments/variant_real.py --name v26f --groups "$G" --z 0.3125 --excl 0.5,0.75,1000 --tk $TK --excl_groups "2,3,5|1,3" --out submissions/sub_1116_v26f.csv > runs/build_v26f.log 2>&1
"$PY" -I -X utf8 experiments/excl/verify_fusion.py --groups "$G" --z 0.3125 --tk $TK --sub submissions/sub_1116_v26f.csv --ref submissions/sub_1116_v26e.csv > runs/verify_v26f.log 2>&1
mkdir -p submissions/upload_1116_v26f
cp submissions/sub_1116_v26f.csv submissions/upload_1116_v26f/submission_player.csv
md5sum submissions/sub_1116_v26f.csv
sha256sum submissions/upload_1116_v26f/submission_player.csv
wc -c -l submissions/upload_1116_v26f/submission_player.csv
tail -n 3 runs/build_v26f.log
tail -n 4 runs/verify_v26f.log
date '+%F %T 第二十六版 f 結束'
