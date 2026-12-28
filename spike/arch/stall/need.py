"""Run repro's first stalling scenario and print each request's block need just before and after its load is
promoted. Usage (0.35.0): python need.py ; (main): python on_main.py need.py"""
import sys
sys.path.insert(0, "spike/arch/stall")
import repro as R

orig = R.Scheduler._update_waiting_for_remote_kv


def promote(self, r):
    before = self._request_remaining_blocks(r)
    orig(self, r)
    if r.request_id in ("A", "B"):
        print(f"promote {r.request_id}: need {before} -> {self._request_remaining_blocks(r)}, "
              f"free={self.kv_cache_manager.block_pool.get_num_free_blocks()}")


R.Scheduler._update_waiting_for_remote_kv = promote
R.scenario(9, 16, "fcfs", True, ((49, 0), (113, 0)), 16)
