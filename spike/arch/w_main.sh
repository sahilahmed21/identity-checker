#!/bin/bash
# WSL wrapper for the vLLM main target (commit 31f9bd03): spike/arch/w_main.sh <command>
cd "$(dirname "$0")/../.." && source ~/idc/.venv-main/bin/activate && export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TRITON_INTERPRET=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. && "$@"
