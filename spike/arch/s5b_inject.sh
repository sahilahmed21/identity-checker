#!/bin/bash
# Stage 5b injected faults: each found by search in both tiers. Controls on the same profiles: s5b_controls.sh.
cd /mnt/c/Users/sahil/.t3/projects/identity-checker && source ~/idc/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 PYTHONHASHSEED=0
for c in "swa swa-free 300" "swa-full swa-free 300" "swa-hybrid swa-free 300" "offloading noflush 1000" \
         "offloading-sync noflush 1000" "offloading-sync earlysync 300"; do
  set -- $c
  for a in "" --async; do
    python -m idcheck campaign --n $3 --workers 6 --model $1 --variant fix:73405,inject:$2 --seed0 920000 $a 2>/dev/null
    python -m idcheck campaign --n 150 --workers 4 --model $1 --variant fix:73405,inject:$2 --seed0 920000 --tier paired $a 2>/dev/null
  done
done | python -c '
import json, sys
for line in sys.stdin:
    d = json.loads(line)
    first = min((v["seed"] for v in d["first"].values()), default=None)
    print(d["model"], d["variant"].split(",")[1], d["tier"], "async" if d["async"] else "sync", d["statuses"],
          "first_seed", first, "divergences", d["divergences"], sorted(d["workloads_by_check"].items()))'
