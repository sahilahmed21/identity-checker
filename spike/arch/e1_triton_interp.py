# E1: run vLLM's real worker-side Mamba state-index Triton kernel on CPU (TRITON_INTERPRET=1)
import os, time
assert os.environ.get("TRITON_INTERPRET") == "1"
import torch
from vllm.triton_utils import triton
from vllm.v1.worker.mamba_utils import get_aligned_state_indices_multi_group_kernel as K
BS, groups, reqs, slots, width = 16, 2, 3, 2, 8
tables = [torch.arange(g*100, g*100 + reqs*width, dtype=torch.int32).reshape(reqs, width) for g in range(groups)]
ptrs = torch.tensor([t.data_ptr() for t in tables], dtype=torch.int64)
seq_lens = torch.tensor([1, 17, 40], dtype=torch.int32)
out = torch.full((groups, reqs, slots), -1, dtype=torch.int32)
t0 = time.time()
K[(1,)](ptrs, seq_lens, out, width, seq_lens.stride(0), out.stride(0), out.stride(1), out.stride(2), reqs,
        CACHE_BLOCK_SIZE=BS, NUM_GROUPS=groups, BLOCK_GROUPS=triton.next_power_of_2(groups),
        NUM_STATE_SLOTS=slots, BLOCK_STATE_SLOTS=triton.next_power_of_2(slots), BLOCK_ROWS=4, num_warps=1)
dt = time.time() - t0
exp = torch.stack([torch.stack([t[r, max((int(seq_lens[r]) - 1)//BS, 0):][:slots] for r in range(reqs)]) for t in tables])
print("interp_ok", torch.equal(out, exp), "ms", round(dt*1000, 1)); print(out.tolist())
