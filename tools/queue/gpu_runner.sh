#!/bin/bash
# GPU 工作佇列：一次只跑一個工作，避免顯示卡記憶體互搶。
# 要增減後面的工作，直接編輯同資料夾的 gpu_queue.txt（每行一個指令，空行代表結束）。
cd .
PY="python"
DATA="--cache data/cache/train --split data/split/val_v1.json --workers 12"
EVAL="data/cache/train data/split/val_v1.json"
Q="$(dirname "$0")/gpu_queue.txt"
LOG=./runs/gpu_queue.log
while true; do
  job=$(head -n 1 "$Q")
  [ -z "$job" ] && break
  sed -i '1d' "$Q"
  echo "[$(date '+%m/%d %H:%M')] 開始: $job" >> "$LOG"
  eval "$job"
  rc=$?
  echo "[$(date '+%m/%d %H:%M')] 結束 exit=$rc: $job" >> "$LOG"
done
echo "[$(date '+%m/%d %H:%M')] 佇列清空" >> "$LOG"
