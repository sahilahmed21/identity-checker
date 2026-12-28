"""spike/arch/stall/repro.py against the installed vLLM main, with main's test helpers (not 0.35.0's)."""
import os
import runpy
import sys

sys.path.append(os.path.expanduser("~/idc/vllm-31f9"))  # tests/ only: vllm itself is the installed wheel
sys.argv = ["repro.py", *sys.argv[1:]]
runpy.run_path("spike/arch/stall/repro.py", run_name="__main__")
