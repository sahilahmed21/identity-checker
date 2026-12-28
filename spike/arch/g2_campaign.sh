#!/bin/sh
# Stage 3 (G2) paired campaign: both tiers on every seed, stock-fixed variant (fix:73405).
# Usage (WSL, venv active, from the repo root): sh spike/arch/g2_campaign.sh
# Three processes (about 1.2 GB each). Summaries go to spike/arch/g2/*.json, rows to runs.jsonl,
# divergences to replays/.
export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 OMP_NUM_THREADS=1
out=spike/arch/g2
c() { name=$1; shift; python -m idcheck campaign --tier paired --variant fix:73405 "$@" > $out/$name.json 2> $out/$name.err; }
( c hybrid_sync --model hybrid --n 450 ) &
( c hybrid_async --model hybrid --n 450 --async ) &
( c attn_sync --model attn --n 500
  c attn_async --model attn --n 500 --async
  c hybrid_sync_2 --model hybrid --n 50 --seed0 450
  c hybrid_async_2 --model hybrid --n 50 --seed0 450 --async
  c faithful_sync --model faithful --n 300
  c faithful_async --model faithful --n 300 --async ) &
wait
