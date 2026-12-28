"""Directed check: the scenario from upstream PR #73405's test, run through the shadow checker.
Expect violations on stock 0.35.0 and none with IDC_FIX=1."""
import os
import harness as H

tokens_a = [100 + i for i in range(120)]
tokens_b = [5000 + i for i in range(80)]
spec = dict(cfg=dict(blocks=12, seqs=5, budget=64, lpt=32),
            reqs=[(0, tokens_a, 9, 4), (1, tokens_b, 0, 4), (int(os.environ.get("ARR", 3)), tokens_a, 0, 4)])
v, _ = H.run_workload(None, "priority", spec=spec)
print(f"fix={os.environ.get('IDC_FIX', '0')} violations={v[:3]} total={len(v)}")
