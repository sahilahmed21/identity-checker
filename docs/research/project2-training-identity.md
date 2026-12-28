# Project 2 (tensor identity across training GPUs): findings, 2026-12-25

Status: research only, nothing built. The original ranking doc scored it 52.5 against 53.5 for
project 1.

## Confirmed
- **PyTorch #210364 (DDP):** `optimize_ddp` python_reducer with `find_unused_parameters=True`
  silently pairs unrelated same-shape gradients across ranks, or hangs when shapes differ.
  <https://github.com/pytorch/pytorch/issues/210364>
- **PyTorch #210490 (FSDP2):** rank-divergent execution order of nested `fully_shard` modules
  silently mixes parameter shards during all-gather. It links the old RFC #75373 (validate FSDP
  execution order). <https://github.com/pytorch/pytorch/issues/210490>
- No merged fix was found for either as of 2026-12-25.
- `TORCH_DISTRIBUTED_DEBUG=DETAIL` fingerprints only OpType, TensorShape, dtypes, device types and
  sequence number. It has no tensor identity, so the gap is real.

## Prior art
- TTrace / nnTrace (2506.09280; NeurIPS 2026 poster): compares against a single-device reference.
- TrainVerify (2506.15961): verifies parallel-plan equivalence.
- TrainCheck (OSDI '25): invariants; caught 18 of 20 silent errors.
- Silent inconsistency in DP fine-tuning (2602.14462).
- Rank-provenance gap (2612.06664).

## Not verified
The ranking doc's "Amazon Plumbline, 32 of 61 silent" claim: no trace found. Treat it as
unsourced.

## Main risk
A name-and-step tag on collectives may be enough, and RFC #75373 points that way. That would make
this a small PyTorch patch, not a project. The one-day gate in the original plan (collect 15 past
bugs and try the plain tag) still stands.
