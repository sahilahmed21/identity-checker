#!/bin/bash
# WSL wrapper: spike/arch/stall/w.sh <python args>
cd "$(dirname "$0")/../../.." && source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1 TRITON_INTERPRET=1 PYTHONDONTWRITEBYTECODE=1 && python "$@"
