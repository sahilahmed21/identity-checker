"""Prompt 1 = P + T, prompt 2 = T + Q (T block-aligned). With IDC_INJECT=keycollide
prompt 2's first blocks hash like prompt 1's later ones and hit them: the KV is initialised and
owned, so an init/ownership check passes, but it encodes the other history."""
import os
import harness as H

p1 = list(range(1, 33))
p2 = list(range(40, 72))
tail = [7] * 32
spec = dict(cfg=dict(blocks=40, seqs=4, budget=128, lpt=0),
            reqs=[(0, p1 + tail, 0, 2), (4, tail + p2, 0, 2)])
v, _ = H.run_workload(None, "fcfs", spec=spec)
kinds = sorted({k for k, _, _ in v})
print(f"inject={os.environ.get('IDC_INJECT', '-')} violations={len(v)} kinds={kinds} first={v[:1]}")
