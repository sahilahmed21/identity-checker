#!/bin/bash
# WSL wrapper: spike/arch/stall/w.sh <python args>
cd /mnt/c/Users/sahil/.t3/projects/identity-checker && source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 PYTHONDONTWRITEBYTECODE=1 && python "$@"
