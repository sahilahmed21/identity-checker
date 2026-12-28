"""Faithful tier (architecture v2 §4): vLLM's own GPU-worker state code on int64 shadow tensors.

Real code, under TRITON_INTERPRET=1: request add/update/finish, block tables, slot mappings,
position and input-token kernels, zeroing, the copy-on-write kernel, Mamba pre-copy, post-align,
aligned state indices, prefill checkpoint placement and the post-step update. Shadowed: the model's
forward pass, which is `worker.execute`, the same as in the fast tier.
"""
import os
from types import SimpleNamespace

import numpy as np
import torch

from . import worker
from .adapters import vllm035
from .oracle import Oracle, Slot

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("the faithful tier needs TRITON_INTERPRET=1")

from vllm.platforms import current_platform

current_platform.device_type = "cpu"  # GPU-worker buffers on host memory

from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker import mamba_utils as MU
from vllm.v1.worker import utils as WU
from vllm.v1.worker.gpu import input_batch as IB
from vllm.v1.worker.gpu import model_runner as MR
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

# A slot holds a model value (non-negative), its complement once the block has been reallocated (the
# bytes stay, as in real memory, but no longer count as written), or NEVER.
NEVER = -2**63
CPU = torch.device("cpu")
MAX_MODEL_LEN = 2048


def _copy_blocks(kv_caches, num_blocks, copies):
    """The CUDA branch of `copy_kv_cache_blocks_inplace` (the CPU branch never launches the kernel).
    One tensor holds every layer here, so there is nothing to deduplicate."""
    ids = np.array(copies, dtype=np.int64).T
    if np.intersect1d(*ids).size:
        raise vllm035.Unmodeled("chained_block_copies")
    runs = WU._block_copy_runs(kv_caches[0], ids)
    runs[2] //= 8
    # The kernel reads `runs` row-major, but `ids` is a transpose, so numpy returns it column-major. On
    # CUDA `async_tensor_h2d` packs it while staging into pinned memory; there is none here.
    runs = np.ascontiguousarray(runs)
    WU._copy_runs_kernel[(runs.shape[1], triton.cdiv(int(runs[2].max()), 4096))](
        torch.from_numpy(runs), runs.shape[1], WORD=tl.int64, BLOCK=4096)


MR.copy_kv_cache_blocks_inplace = _copy_blocks  # only GPUModelRunner, which only this module drives
# Splits one temporal-state copy over 16 programs for GPU memory bandwidth. Same bytes either way, but
# the interpreter runs programs one by one, so 16 made the Mamba copy kernels most of a run's time.
MU._TEMPORAL_TILES = 1
if vllm035.MAIN:  # the shadow Mamba spec has one temporal state, so no 8-bit SSM scale page to move with it
    MU._mamba2_ssm_scale_pages = lambda spec: 0

# inject:slotmap, the G2 worker-side fault: one request's writes land one block further on.
_orig_slot_mappings = BlockTables.compute_slot_mappings


def _compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
    mapping = _orig_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out)
    if "inject:slotmap" in vllm035._variant:
        for row, req in enumerate(idx_mapping.tolist()):
            if req == self.max_num_reqs - 1:  # the first request state slot handed out
                slots = mapping[0, int(query_start_loc[row]):int(query_start_loc[row + 1])]
                slots.add_(self.block_sizes[0]).remainder_(self.idcheck_num_slots)
    return mapping


BlockTables.compute_slot_mappings = _compute_slot_mappings


class _Block:
    """One storage block of the shadow tensor, seen as the oracle's list of slot records."""

    def __init__(self, oracle, unit):
        self.oracle, self.unit = oracle, unit

    def __len__(self):
        return self.oracle.bs

    def __getitem__(self, off):
        value = int(self.oracle.kv[self.unit, off])
        if value == NEVER:
            return None
        gen = self.oracle.gen.get(self.unit, 0)
        stale = value < 0
        return Slot(~value if stale else value, gen - stale, None, self.oracle.step)

    def __setitem__(self, off, slot):
        self.oracle.kv[self.unit, off] = NEVER if slot is None else slot.value


class FaithfulOracle(Oracle):
    """The same oracle, with slot contents held in the tensor that vLLM's kernels read and write.

    A slot's write generation travels with its bytes (as a sign bit), so kernel copies carry it too.
    """

    kv = None  # [num_blocks, block_size] int64; a Mamba state is slot 0 of its block

    def allocate(self, unit):
        super().allocate(unit)
        block = self.kv[unit]
        block.copy_(torch.where(block >= 0, ~block, block))

    def _block(self, unit):
        return _Block(self, unit)


class _Runner:
    """The request-state methods of `GPUModelRunner`, unchanged, on the few attributes they use."""

    finish_requests = MR.GPUModelRunner.finish_requests
    _remove_request = MR.GPUModelRunner._remove_request
    add_requests = MR.GPUModelRunner.add_requests
    update_requests = MR.GPUModelRunner.update_requests
    postprocess_sampled = MR.GPUModelRunner.postprocess_sampled

    pooling_runner = pooling_params = speculator = encoder_cache = pp_handler = None
    prompt_logprobs_worker = adaptive_verification = sampler = None
    is_last_pp_rank = False  # skips the sampler and penalty state
    replayssm_block_copy_tensors = ()


class _Cuda(torch.Tensor):
    is_cuda = True  # compute_aligned_state_indices asserts a GPU tensor before launching its kernel


def _model_state(vc, kc, block_tables, kv, mamba):
    cls = MambaHybridModelState if mamba else DefaultModelState
    st = cls.__new__(cls)  # the real constructor needs a loaded model
    st.mm_prefix_ranges = st.rope_state = st.prompt_embeds_state = None
    if not mamba:
        return st
    n = vc.scheduler_config.max_num_seqs
    group = kc.kv_cache_groups[vllm035.MAMBA_GROUP]
    spec = group.kv_cache_specs[group.layer_names[0]]
    context = {name: SimpleNamespace(kv_cache=[kv[:, :1]]) for name in group.layer_names}
    # shortcut: one temporal state per layer, so the shifted conv-window copy (only non-zero with
    # speculative decoding) is not run; add a conv state when speculation is modelled.
    st.model = SimpleNamespace(
        get_mamba_state_copy_funcs=lambda types: {t: (get_temporal_copy_spec,) for t in types})
    st.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context),
                                     num_speculative_tokens=0)
    st.cache_config, st.max_num_reqs, st.device = vc.cache_config, n, CPU
    st.num_accepted_tokens_gpu = torch.ones(n, dtype=torch.int32)
    st.prefix_caching, st._use_replayssm_trackers, st.recoverssm = True, False, None
    st._mamba_num_accepted_tokens_batch = st._mamba_ctx = st._mamba_state_copy_funcs = None
    st._mamba_state_idx_gpu = torch.zeros(n, dtype=torch.int32)
    st._mamba_src_col_gpu = torch.full((n,), -1, dtype=torch.int32)
    st._mamba_src_off_gpu = torch.zeros(n, dtype=torch.int32)
    st.initialize_kv_cache(kc, block_tables)
    st.spec = spec
    return st


class FaithfulWorker:
    def __init__(self, scheduler, oracle, profile):
        self.s, self.oracle, self.profile = scheduler, oracle, profile
        vc, kc = scheduler._idcheck_config
        bs, self.mamba_block = profile["block_size"], profile.get("mamba_block")
        num_blocks, n = profile["blocks"], profile["max_num_seqs"]
        tokens = max(profile["max_batched_tokens"], n)
        oracle.kv = self.kv = torch.full((num_blocks, bs), NEVER, dtype=torch.int64)
        self.w, self.full = profile.get("sliding_window"), profile.get("full", True)
        self.two = bool(self.w and self.full)
        sizes = [bs] * (1 + self.two) + ([self.mamba_block] if self.mamba_block else [])
        reach = [0] * len(sizes)
        if self.w:
            reach[1 if self.two else 0] = self.w - 1  # `SlidingWindowManager.sliding_window_reach`
        self.block_tables = BlockTables(
            sizes, n, tokens, [MAX_MODEL_LEN // size + 2 for size in sizes], CPU, sliding_window_reach=reach)
        self.block_tables.idcheck_num_slots = num_blocks * bs
        group = SimpleNamespace(
            kv_cache_spec=AttentionSpec(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.int64),
            kv_cache_group_id=0, layer_names=["layer"], kernel_block_stride=0)
        r = self.r = _Runner()
        r.req_states = RequestState(n, MAX_MODEL_LEN, tokens, 0, 50272, CPU)
        r.block_tables, r.kv_caches = self.block_tables, [self.kv]
        r.kv_cache_config = SimpleNamespace(num_blocks=num_blocks)
        r.kv_block_zeroer = WU.KVBlockZeroer(
            CPU, [group], [bs], {"layer": SimpleNamespace(kv_cache=self.kv)}, num_blocks)
        r.model_state = _model_state(vc, kc, self.block_tables, self.kv, self.mamba_block)
        r.draft_tokens_handler = r.lora_state = SimpleNamespace(
            discard=lambda *a: None, add_request=lambda *a: None, remove_request=lambda *a: None)
        self.checkpoints = None
        if self.mamba_block:
            vc.cache_config.hash_block_size = kc.hash_block_size
            vc.cache_config.cache_hit_alignment_tokens = kc.cache_hit_alignment_tokens
            alignment = bs if profile["ckpt_blocks"] else None
            self.checkpoints = MambaPrefillCheckpointBuilder(
                *(vc,) if vllm035.MAIN else (vc, r.model_state.spec), alignment)
        self.input_ids = torch.zeros(tokens, dtype=torch.int32)
        self.positions = torch.zeros(tokens, dtype=torch.int32)
        self.seq_lens = torch.zeros(n, dtype=torch.int32)
        self.tables = {}  # rid -> per group [(unit, generation when received)]; only for staleness

    def plan(self, out):
        """Record, at schedule time, the generation of every block the scheduler hands out."""
        vllm035.check_modeled(out, self.profile.get("offload"))
        for rid in (out.finished_req_ids or set()) | (out.preempted_req_ids or set()):
            self.tables.pop(rid, None)
        refs = lambda ids: [[self.oracle.ref(u) for u in group or ()] for group in ids]
        if vllm035.MAIN:  # detached checkpoint blocks: note their generation now, as the fast tier does
            out._idcheck_ckpt = {rid: (offset, self.oracle.ref(unit)) for rid, (offset, unit) in
                                 (out.mamba_prefill_checkpoints or {}).get(vllm035.MAMBA_GROUP, {}).items()}
        for new in out.scheduled_new_reqs:
            self.tables[new.req_id] = refs(new.block_ids)
        cached = out.scheduled_cached_reqs
        for rid, ids in zip(cached.req_ids, cached.new_block_ids):
            if ids is not None:
                self.tables[rid] = [t + new for t, new in zip(self.tables[rid], refs(ids))]
        return out

    def _ref(self, rid, group, col, unit):
        held = self.tables[rid][group]
        return held[col] if col < len(held) and held[col][0] == unit else self.oracle.ref(unit)

    def prepare(self, out, ledgers):
        """`execute_model` up to the connector's `pre_forward`: worker state, zeroing and copy-on-write, the
        block tables, then the Mamba pre-copy and state placement."""
        oracle, r, bs = self.oracle, self.r, self.oracle.bs
        r.finish_requests(out)
        r.add_requests(out)
        r.update_requests(out)  # zeroing, then copy-on-write
        self.block_tables.apply_staged_writes()
        oracle.check_moved()
        self._batch = None
        if not out.total_num_scheduled_tokens:
            return
        rids = list(out.num_scheduled_tokens)
        n, states = len(rids), r.req_states
        slots = [states.req_id_to_index[rid] for rid in rids]
        idx = torch.tensor(slots, dtype=torch.int32)
        qsl = torch.tensor([0] + [out.num_scheduled_tokens[rid] for rid in rids], dtype=torch.int32)
        qsl = qsl.cumsum(0, dtype=torch.int32)
        num_tokens = int(qsl[-1])
        computed = states.num_computed_tokens.gpu
        self.input_ids.fill_(-1)
        self.seq_lens.zero_()
        IB.prepare_prefill_inputs(self.input_ids, states.next_prefill_tokens, idx, qsl,
                                  states.all_token_ids.gpu, states.prefill_len.gpu, computed)
        IB.prepare_pos_seq_lens(idx, qsl, computed, self.positions, self.seq_lens)
        seq_lens = self.seq_lens[:n]
        cu_num_logits = torch.arange(n + 1, dtype=torch.int32)
        IB.combine_sampled_and_draft_tokens(
            self.input_ids, idx, states.last_sampled_tokens, qsl, seq_lens, states.prefill_len.gpu,
            states.draft_tokens, cu_num_logits, n, 1)
        block_tables = self.block_tables.gather_block_tables(idx, n, num_computed_tokens=computed)
        slot_mappings = self.block_tables.compute_slot_mappings(idx, qsl, self.positions, num_tokens)
        lengths = self.block_tables.num_blocks.np
        null = self.s.kv_cache_manager.block_pool.null_block.block_id
        ends = seq_lens.tolist()
        starts = [end - int(qsl[i + 1] - qsl[i]) for i, end in enumerate(ends)]
        # Null blocks first, in the fast planner's order: the two traces must list violations alike.
        first_live = lambda g, start: (max(0, start - self.w + 1) // bs
                                       if self.w and (g == 1 or not self.two) else 0)
        for row, rid in enumerate(rids):
            for g in range(1 + self.two):
                for unit in block_tables[g][row, first_live(g, starts[row]):-(-ends[row] // bs)].tolist():
                    if unit == null:  # the gather kernel nulls only what is below the window
                        oracle.report_null_block(rid, unit)
        mamba = {}
        if self.mamba_block:
            state = r.model_state
            state.preprocess_state(SimpleNamespace(num_reqs=n, idx_mapping=idx, query_start_loc=qsl),
                                   block_tables, None, computed)
            aligned = state._mamba_ctx.compute_aligned_state_indices(seq_lens.as_subclass(_Cuda), n)
            planned = getattr(out, "_idcheck_ckpt", {})
            checkpoint = self.checkpoints.build(
                SimpleNamespace(seq_lens_cpu_upper_bound=seq_lens, query_start_loc_cpu=qsl,
                                query_start_loc=qsl, block_table_tensor=block_tables[1],
                                mamba_prefill_checkpoints={
                                    row: (planned[rid][0], planned[rid][1][0])
                                    for row, rid in enumerate(rids) if rid in planned}), list(range(n)))
            for row, rid in enumerate(rids):
                req, start = slots[row], starts[row]
                src = int(state._mamba_src_col_gpu[req])
                new = int(state._mamba_state_idx_gpu[req])
                held = int(lengths[1, req])
                if max(src, new) >= held:
                    raise vllm035.Unmodeled("mamba_block_table_too_short")
                dst = int(aligned[0, row, 0])
                if src >= 0 and src != new:  # the kernel copied it; check what it read
                    unit = int(block_tables[1][row, src])
                    expected = ledgers[rid].states
                    if unit == null:
                        oracle.report_null_block(rid, unit)
                    oracle.read(self._ref(rid, 1, src, unit), 0,
                                expected[start] if start < len(expected) else None, rid, worker.MAMBA)
                    oracle.consume(unit, rid)
                    oracle.check_write(dst, rid)  # the kernel's write, which does not pass through `write`
                if dst == null:
                    oracle.report_null_block(rid, dst)
                ckpt, ckpt_end = None, 0
                if vllm035.MAIN:
                    if checkpoint is not None and checkpoint.offsets[row]:
                        assert int(checkpoint.state_indices[row]) == planned[rid][1][0]
                        ckpt, ckpt_end = planned[rid][1], start + checkpoint.offsets[row]
                elif checkpoint is not None and checkpoint.offsets[row]:
                    col = int(checkpoint.block_cols[row])
                    unit = int(checkpoint.state_indices[row])
                    if 0 <= col < held and unit != null:
                        ckpt = self._ref(rid, 1, col, unit)
                        ckpt_end = start + checkpoint.offsets[row]
                mamba[rid] = vllm035.MambaRow(None, self._ref(rid, 1, new, dst), ckpt, ckpt_end)
        self._batch = (rids, slots, idx, qsl, seq_lens, cu_num_logits, block_tables, slot_mappings, starts, ends,
                       lengths, mamba)

    def execute(self, out, ledgers):
        """The rest of `execute_model` + `sample_tokens` up to `post_forward`, without the model."""
        if self._batch is None:
            return {}
        oracle, r, bs, states = self.oracle, self.r, self.oracle.bs, self.r.req_states
        rids, slots, idx, qsl, seq_lens, cu_num_logits, block_tables, slot_mappings, starts, ends, lengths, mamba = (
            self._batch)
        n = len(rids)
        num_sampled = torch.ones(n, dtype=torch.int32)
        num_sampled, num_rejected = IB.get_num_sampled_and_rejected(
            num_sampled, seq_lens, cu_num_logits, idx, states.prefill_len.gpu)

        rows, writes, writes2, window = [], {}, {}, {}
        for row, rid in enumerate(rids):
            start, end = starts[row], ends[row]
            need = -(-end // bs)
            tables, targets = [], []
            for g in range(1 + self.two):
                if need > int(lengths[g, slots[row]]):
                    raise vllm035.Unmodeled("block_table_too_short")
                tables.append([self._ref(rid, g, col, unit)
                               for col, unit in enumerate(block_tables[g][row, :need].tolist())])
                targets.append([])
                for p, slot in zip(range(start, end), slot_mappings[g, int(qsl[row]):int(qsl[row + 1])].tolist()):
                    if slot < 0:
                        raise vllm035.Unmodeled("pad_slot_for_real_token")
                    unit, off = divmod(slot, bs)
                    targets[g].append((self._ref(rid, g, p // bs, unit), off))
            refs, writes[rid] = tables[0], targets[0]
            if self.two:
                window[rid], writes2[rid] = tables[1], targets[1]
            # The worker's own token buffer; one extra entry means "not the last prompt chunk".
            tokens = [-1] * start + self.input_ids[int(qsl[row]):int(qsl[row + 1])].tolist()
            tokens += [] if int(num_sampled[row]) else [-1]
            rows.append((rid, SimpleNamespace(all_token_ids=tokens), start, end - start, refs))
        plan = vllm035.Plan([], [], rows, mamba, writes, self.w, self.full, window, writes2)
        sampled = worker.execute(plan, oracle, ledgers)
        tokens = torch.tensor([[(sampled[rid] or [0])[0]] for rid in rids], dtype=torch.int64)
        self._sampled = (idx, tokens, num_sampled, num_rejected, qsl)
        return sampled

    def postprocess(self):
        """`postprocess_sampled` and `model_state.postprocess_state`, after the connector's `post_forward`."""
        self.r.postprocess_sampled(*self._sampled)
