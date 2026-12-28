import os

# The faithful tier runs vLLM's kernels in the Triton interpreter. Kernels pick their backend when
# vLLM is imported, so this has to be set before any test imports it.
os.environ.setdefault("TRITON_INTERPRET", "1")
