"""The reference side must not be able to reach engine state (architecture v2 §2.4)."""
import subprocess
import sys
from pathlib import Path


def test_model_and_oracle_load_no_vllm():
    code = ("import sys, idcheck.model, idcheck.oracle; "
            "print([m for m in sys.modules if m == 'vllm' or m.startswith('vllm.')])")
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
