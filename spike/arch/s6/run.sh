#!/bin/bash
# usage: bash spike/arch/s6/run.sh <eval.py args>   (from WSL; scratch databases go to ~/idc/s6eval)
cd "$(dirname "$0")/../../.." && bash spike/arch/w.sh python spike/arch/s6/eval.py "$@"
