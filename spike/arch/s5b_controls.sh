#!/bin/bash
# Stage 5b controls on fix:73405. Campaign ids s5b-* in campaigns.db; one JSON summary per line.
# Usage: bash spike/arch/s5b_controls.sh fast|paired
cd /mnt/c/Users/sahil/.t3/projects/identity-checker && source ~/idc/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 PYTHONHASHSEED=0
for m in swa swa-full swa-hybrid offloading offloading-hybrid offloading-sync offloading-hybrid-sync; do
  if [ "$1" = fast ]; then
    python -m idcheck campaign --n 1000 --workers 6 --model $m --variant fix:73405 --seed0 900000 2>/dev/null
    python -m idcheck campaign --n 1000 --workers 6 --model $m --variant fix:73405 --seed0 901000 --async 2>/dev/null
  else
    python -m idcheck campaign --n 150 --workers 4 --model $m --variant fix:73405 --seed0 910000 --tier paired 2>/dev/null
    python -m idcheck campaign --n 150 --workers 4 --model $m --variant fix:73405 --seed0 911000 --tier paired --async 2>/dev/null
  fi
done
