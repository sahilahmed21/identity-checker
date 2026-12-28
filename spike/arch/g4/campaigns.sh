#!/bin/bash
# Stage 7 campaigns on vLLM main, stock. One JSON summary per line in spike/arch/g4/<part>.jsonl.
# Usage (WSL): bash spike/arch/w_main.sh bash spike/arch/g4/campaigns.sh random|pct|pct-async|paired
P="attn hybrid offload offload-hybrid swa swa-full swa-hybrid offloading offloading-hybrid offloading-sync offloading-hybrid-sync"
run() { python -m idcheck campaign --workers 6 "$@" 2>spike/arch/g4/last_campaign.err | tail -1; }
i=0
for m in $P; do
  i=$((i + 1)); s=$((1000000 * i))
  case $1 in
  random)
    run --model $m --budget 270 --faithful-share 0.1 --seed0 $s
    run --model $m --budget 270 --faithful-share 0.1 --seed0 $((s + 300000)) --async ;;
  pct)
    run --model $m --budget 240 --faithful-share 0.1 --strategy pct --seed0 $((s + 600000)) ;;
  pct-async)
    run --model $m --budget 240 --faithful-share 0.1 --strategy pct --seed0 $((s + 800000)) --async ;;
  paired)
    run --model $m --n 100 --tier paired --seed0 $((s + 900000))
    run --model $m --n 100 --tier paired --seed0 $((s + 950000)) --async ;;
  esac
done > spike/arch/g4/$1.jsonl
