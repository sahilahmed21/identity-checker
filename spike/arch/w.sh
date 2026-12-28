#!/bin/bash
cd /mnt/c/Users/sahil/.t3/projects/identity-checker && source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TRITON_INTERPRET=1 PYTHONPATH=. && "$@"
