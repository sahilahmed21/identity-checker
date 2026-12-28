"""The same stall with a larger pool: one short and one longer request. Usage: scale.py"""
import sys
sys.path.insert(0, "spike/arch/stall")
import repro as R
for long in (497, 977, 1969):
    R.MAX_LEN = long + 47  # the pool can't be smaller than one max_model_len request
    for blocks in range(R.MAX_LEN // 32 + 2, R.MAX_LEN // 32 + 16):  # the startup check's minimum, upwards
        hit = R.scenario(blocks, 16, "fcfs", True, ((49, 0), (long, 0)), 16)
        if hit:
            print(f"STALL num_blocks={blocks} max_model_len={R.MAX_LEN} prompt_lens=(49,{long})")
            R.scenario(blocks, 16, "fcfs", True, ((49, 0), (long, 0)), 16, verbose=True)
            break
    else:
        print("no stall", long)
