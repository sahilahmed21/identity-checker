#!/bin/bash
# Stage 5c campaigns, after the step-order fix. One JSON summary per line in spike/arch/s5c/<part>.jsonl.
# Usage (WSL): bash spike/arch/s5c/campaigns.sh 72696|fast|paired
cd /mnt/c/Users/sahil/.t3/projects/identity-checker && source ~/idc/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 PYTHONHASHSEED=0
P="attn hybrid offload offload-hybrid swa swa-full swa-hybrid offloading offloading-hybrid offloading-sync offloading-hybrid-sync"
run() { python -m idcheck campaign "$@" 2>/dev/null; }
case $1 in
72696)  # the same seeds on each variant
  for v in stock fix:73405 fix:73405,fix:72696; do
    run --n 2000 --workers 6 --model offloading-hybrid-sync --variant $v --seed0 930000
    run --n 2000 --workers 6 --model offloading-hybrid-sync --variant $v --seed0 933000 --async
  done ;;
fast)
  for m in $P; do
    run --n 1000 --workers 6 --model $m --variant fix:73405 --seed0 940000
    run --n 1000 --workers 6 --model $m --variant fix:73405 --seed0 941000 --async
  done ;;
paired)
  for m in $P; do
    run --n 150 --workers 4 --model $m --variant fix:73405 --seed0 950000 --tier paired
    run --n 150 --workers 4 --model $m --variant fix:73405 --seed0 951000 --tier paired --async
  done ;;
esac > spike/arch/s5c/$1.jsonl
