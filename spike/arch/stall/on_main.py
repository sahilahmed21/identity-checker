"""Run repro.py (or another script) against a vLLM main checkout on CPU, reusing the 0.35.0 install's venv.
The compiled extension of main is not built, so its op wrappers are mocked; the scheduler never calls them.
Usage: PYTHONPATH=<main checkout> python on_main.py <script> [args]"""
import runpy
import sys
import types
from unittest.mock import MagicMock

custom = MagicMock()
sys.modules["vllm._C"] = types.ModuleType("vllm._C")
sys.modules["vllm._custom_ops"] = custom
sys.modules["vllm.vllm_flash_attn"] = MagicMock()
import vllm  # noqa: E402

vllm._custom_ops = custom
import vllm.v1.core.sched.scheduler as m  # noqa: E402

from vllm.model_executor.models import registry  # noqa: E402

registry._run_in_subprocess = lambda fn: fn()  # the subprocess would not see the mocks
print("scheduler:", m.__file__)
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(sys.argv[0], run_name="__main__")
