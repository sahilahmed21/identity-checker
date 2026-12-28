# A1 (architecture v2 §7 Stage 2): do vLLM's KV copy, zeroing and Mamba state-copy kernels move
# int64 values exactly on CPU?  Run: TRITON_INTERPRET=1 python a1_copy_kernels.py
import os
import traceback
from types import SimpleNamespace

assert os.environ.get("TRITON_INTERPRET") == "1"
import torch
from vllm.triton_utils import tl
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker import mamba_utils as M
from vllm.v1.worker import utils as U

BIG = 1 << 61  # values that any narrowing or float round-trip would damage
NB = 8  # blocks


def kv(*shape):
    n = 1
    for s in shape:
        n *= s
    return (torch.arange(n, dtype=torch.int64) + BIG).reshape(shape)


def ptr(t):
    return torch.tensor([t.data_ptr()], dtype=torch.int64)


def copy_inplace():
    # On a CPU tensor this function takes its non-CUDA branch, not _copy_runs_kernel.
    cache = kv(NB, 3, 5)
    before = cache.clone()
    U.copy_kv_cache_blocks_inplace([cache], NB, [(1, 4), (2, 7)])
    want = before.clone()
    want[4], want[7] = before[1], before[2]
    assert torch.equal(cache, want)


def copy_runs_kernel():
    cache = kv(NB, 3, 5)
    before = cache.clone()
    runs = U._block_copy_runs(cache, torch.tensor([[1, 2], [4, 7]]).numpy())
    runs[2] //= 8
    U._copy_runs_kernel[(runs.shape[1], 1)](torch.from_numpy(runs), runs.shape[1], WORD=tl.int64, BLOCK=64)
    want = before.clone()
    want[4], want[7] = before[1], before[2]
    assert torch.equal(cache, want)


def zeroer():
    cache = kv(NB, 1, 16, 2)
    before = cache.clone()
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.int64)
    group = SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=["l"], kernel_block_stride=0)
    z = U.KVBlockZeroer(torch.device("cpu"), [group], [16], {"l": SimpleNamespace(kv_cache=cache)}, NB)
    z.zero_block_ids([3, 6])
    want = before.clone()
    want[3], want[6] = 0, 0
    assert torch.equal(cache, want)


# Two states per block, as in a Mamba layer: conv (window 4 x 3, SD layout) and temporal (inner 6).
def mamba_tensors():
    conv, temporal = kv(NB, 4, 3), kv(NB, 6) + (1 << 40)
    meta = (
        torch.tensor([conv.data_ptr(), temporal.data_ptr()], dtype=torch.int64),
        torch.tensor([conv.stride(0) * 8, temporal.stride(0) * 8], dtype=torch.int64),
        torch.tensor([8, 8], dtype=torch.int32),
        torch.tensor([conv.stride(1), 6], dtype=torch.int64),
        torch.tensor([4, 0], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
    )
    return conv, temporal, meta


def precopy(bias):
    def check():
        conv, temporal, meta = mamba_tensors()
        c0, t0 = conv.clone(), temporal.clone()
        table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        src_col = torch.tensor([0, 0], dtype=torch.int32)
        dst_col = torch.tensor([1, 2], dtype=torch.int32)
        M.precopy_mamba_align_fused_kernel[(2, 2, 1)](
            dst_col, src_col, torch.tensor([bias, bias], dtype=torch.int32), ptr(table), table.stride(0), *meta,
            torch.tensor([0, 1], dtype=torch.int32), 2, COPY_BLOCK_SIZE=64, CONV_STATE_DIM_FIRST=False,
            TEMPORAL_TILES=1)
        wc, wt = c0.clone(), t0.clone()
        for row in range(2):
            src = int(table[row, int(src_col[row])])
            dst = int(table[row, int(dst_col[row])])
            wc[dst, :4 - bias] = c0[src, bias:]
            wt[dst] = t0[int(table[row, int(src_col[row]) + bias])]  # temporal: bias picks the column
        assert torch.equal(conv, wc), "conv"
        assert torch.equal(temporal, wt), "temporal"
    return check


def postalign():
    conv, temporal, meta = mamba_tensors()
    c0, t0 = conv.clone(), temporal.clone()
    table = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    accepted = torch.tensor([3], dtype=torch.int32)
    # 17 computed after accepting 3: the running state covers 15 and the block boundary 16 was crossed.
    M.postprocess_mamba_fused_kernel[(1, 2, 1)](
        accepted.clone(), torch.tensor([0], dtype=torch.int32), None, torch.tensor([17], dtype=torch.int32), None,
        ptr(table), table.stride(0), *meta, accepted, torch.tensor([0], dtype=torch.int32), 1, block_size=16,
        COPY_BLOCK_SIZE=64, CONV_STATE_DIM_FIRST=False, HAS_IDX_MAPPING=True, PRECOMPUTED_NEW_COMPUTED=True,
        TEMPORAL_TILES=1)
    needs, bias, dst_col = M.mamba_state_copy_boundary(torch.tensor(15), torch.tensor(17), 16)
    assert bool(needs), "scenario must cross a boundary"
    bias, dst = int(bias), int(table[0, int(dst_col)])
    wc, wt = c0.clone(), t0.clone()
    wc[dst, :4 - bias] = c0[1, bias:]
    wt[dst] = t0[int(table[0, bias])]
    assert torch.equal(conv, wc), "conv"
    assert torch.equal(temporal, wt), "temporal"


CASES = [("copy_kv_cache_blocks_inplace (CPU branch)", copy_inplace), ("_copy_runs_kernel", copy_runs_kernel),
         ("KVBlockZeroer / _zero_kv_blocks_kernel", zeroer),
         ("precopy_mamba_align_fused_kernel -> _copy_mamba_state_block, bias 0", precopy(0)),
         ("precopy_mamba_align_fused_kernel -> _copy_mamba_state_block, bias 1", precopy(1)),
         ("postprocess_mamba_fused_kernel (post-align)", postalign)]
for name, fn in CASES:
    try:
        fn()
        print("PASS", name)
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print("FAIL", name, "|", type(e).__name__, str(e)[:200], f"@ {tb.name}:{tb.lineno}")
