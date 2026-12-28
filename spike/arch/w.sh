#!/bin/bash
cd "$(dirname "$0")/../.." && source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TRITON_INTERPRET=1 PYTHONPATH=. && "$@"
