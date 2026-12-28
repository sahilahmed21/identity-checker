# E2: drive vLLM's real GPU-worker BlockTables on CPU (TRITON_INTERPRET=1) and check slot mapping.
import time, torch
from vllm.platforms import current_platform
current_platform.device_type = 'cpu'  # experiment-only: GPU worker buffers on host memory
from vllm.v1.worker.gpu.block_table import BlockTables
dev = torch.device("cpu")
try:
    bt = BlockTables([16, 16], max_num_reqs=8, max_num_batched_tokens=128,
                     max_num_blocks_per_group=[32, 32], device=dev)
except Exception as e:
    import traceback; traceback.print_exc(limit=-6); raise SystemExit
bt.append_block_ids(0, ([5, 9, 2], [1, 3, 4]), overwrite=True)
bt.append_block_ids(1, ([7], [8]), overwrite=True)
bt.apply_staged_writes()
bt.append_block_ids(0, ([11], [12]), overwrite=False)  # incremental append like CachedRequestData
bt.apply_staged_writes()
idx = torch.tensor([0, 1], dtype=torch.int32)
qsl = torch.tensor([0, 3, 5], dtype=torch.int32)          # req0: 3 tokens, req1: 2 tokens
pos = torch.tensor([46, 47, 48, 0, 1], dtype=torch.int64)
t0 = time.time()
sm = bt.compute_slot_mappings(idx, qsl, pos, 5)
dt = time.time() - t0
exp0 = [2*16+14, 2*16+15, 11*16+0, 7*16+0, 7*16+1]
print("slotmap_ok", sm[0].tolist() == exp0, sm.tolist(), "ms", round(dt*1000, 1))
