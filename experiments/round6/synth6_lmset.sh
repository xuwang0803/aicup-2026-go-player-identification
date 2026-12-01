#!/bin/bash
# synth6（第六輪綜合，11/21）：產生第二十八版用的分組檔與 LM 組清單檔，兩者的 LM 成員順序相同。純 bash，不跑 Python。
# 第 8 組（LM，γ75）＝HEAD 的模型（放在原本 lm31～36 的位置）＋ lm41～46 ＋ TAIL 的模型，每個模型依 w3、w10 的順序；
#   其他八組照抄 runs/groups_v26h.txt。HEAD 預設 lmR6～lmR11（＝第五輪 N12 的換法），TAIL 預設空白。
# 清單檔每行「路徑:成員名」，格式同 runs/round5_1121/synth/lmset_orig24.txt，給 experiments/round5/synth_eval_lmset.py
#   --lmset "名稱|@清單檔" 用；路徑規則同 experiments/round6/cline28_pipeline.sh 步驟 0（tta_full 有就寫相對路徑，否則寫
#   round5_1121/synth/lm 的絕對路徑），所以 cline28 從分組檔推出的清單會和這裡逐行相同。
# 只寫 runs/round6_1121/synth6/；正式用的分組檔由主對話 cp -n 成 runs/groups_v28_<NAME>.txt，新頭檔由主對話 cp -n 到 runs/head/。
# 自我核對：HEAD="lm31 lm32 lm33 lm34 lm35 lm36" NAME=chk26h 要和 runs/groups_v26h.txt、lmset_orig24.txt 逐字相同。
# 用法（Git Bash）：
#   NAME=N12 bash experiments/round6/synth6_lmset.sh
#   NAME=N18 TAIL="lmR12 lmR13 lmR14 lmR15 lmR16 lmR17" bash experiments/round6/synth6_lmset.sh
set -u
cd . || exit 1
R=runs
O=$R/round6_1121/synth6
: "${NAME:?要給 NAME，例如 N18}"
HEAD=${HEAD:-lmR6 lmR7 lmR8 lmR9 lmR10 lmR11}
TAIL=${TAIL:-}
mkdir -p "$O"
G=$O/groups_v28_$NAME.txt
L=$O/lmset_$NAME.txt
G8="75:"; : > "$L.tmp"; MISS=0; NCP=0
for m in $HEAD lm41 lm42 lm43 lm44 lm45 lm46 $TAIL; do
  for W in 3 10; do
    nm=kgLMT8${m}w$W
    G8="$G8$nm,"
    pa=$R/round5_1121/synth/lm/kgx_B_pldatr_${m}T8_w$W.npz
    pb=$R/tta_full/kgx_B_pldatr_${m}T8_w$W.npz
    if [ -f "$pa" ] && [ -f "$pb" ]; then echo "停止：$nm 的自我測驗檔兩處都有"; rm -f "$L.tmp"; exit 1
    elif [ -f "$pb" ]; then echo "tta_full/kgx_B_pldatr_${m}T8_w$W.npz:$nm" >> "$L.tmp"
    else echo "$pa:$nm" >> "$L.tmp"; [ -f "$pa" ] || { echo "  缺自我測驗檔 $pa"; MISS=$((MISS+1)); }
    fi
    if [ ! -f "$R/head/$nm.npz" ]; then
      if [ -f "$R/round5_1121/synth/lm/head/$nm.npz" ]; then NCP=$((NCP+1)); else echo "  缺正式頭檔 $nm.npz"; MISS=$((MISS+1)); fi
    fi
  done
done
G8=${G8%,}
mv "$L.tmp" "$L"
tr -d '\r' < $R/groups_v26h.txt | tr ';' '\n' | awk -v g="$G8" 'NR==8{print g; next}{print}' | paste -sd';' > "$G"
N=$(wc -l < "$L")
echo "$NAME：LM 組 $N 個成員（不同的模型 $((N/2)) 個；kgLMT8lmR $(grep -c ':kgLMT8lmR' "$L") 個、kgLMT8lm3 $(grep -c ':kgLMT8lm3' "$L") 個）"
echo "  分組檔 $G（第 8 組以外和 groups_v26h.txt 相同：$(diff <(tr -d '\r' < $R/groups_v26h.txt | tr ';' '\n' | sed 8d) <(tr ';' '\n' < "$G" | sed 8d) > /dev/null && echo 是 || echo 否)）"
echo "  清單檔 $L"
[ "$NCP" -gt 0 ] && echo "  有 $NCP 個頭檔還只在 runs/round5_1121/synth/lm/head/，正式檔前要 cp -n 到 runs/head/"
[ "$MISS" -gt 0 ] && { echo "  缺 $MISS 個檔（還沒練完的模型會出現在這裡）"; exit 2; }
exit 0
