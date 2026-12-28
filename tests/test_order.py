"""The harness's per-step order against vLLM's own (architecture v2 §4, shared orchestration glue).

vLLM side: the real `GPUModelRunner.execute_model` / `sample_tokens`, `ActiveKVConnector`, the real
connector classes and `EngineCore.step` / `step_with_batch_queue`, on CPU, with the model and device
kernels replaced by recorders. Harness side: the same hooks during real `idcheck` runs. A vLLM upgrade
that moves, renames or drops a call fails here.

Not seen: order inside a kernel or a worker method, and when queued work on different streams runs.
"""
import contextlib
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from idcheck import run as R
from idcheck import offload, worker
from idcheck.adapters import vllm035

from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker as CW
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import SimpleCPUOffloadConnector
from vllm.v1.engine.core import EngineCore
from vllm.v1.simple_kv_offload import worker as OW
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
from vllm.v1.worker.gpu import kv_connector as KVC
from vllm.v1.worker.gpu import model_runner as MR

# Worker-side connector methods, by connector. Harness and vLLM call the same ones.
CONNECTORS = {
    "SimpleCPUOffloadConnector": (OW.SimpleCPUOffloadWorker, (
        "handle_preemptions", "bind_connector_metadata", "start_load_kv", "wait_for_save", "get_finished",
        "build_connector_worker_meta", "clear_connector_metadata")),
    "OffloadingConnector": (CW.OffloadingConnectorWorker, (
        "handle_preemptions", "start_kv_transfers", "prepare_store_kv", "get_finished",
        "build_connector_worker_meta")),
}
# Present only when the step has that work (or, for prepare_attn, in the tier that gathers block tables).
CONDITIONAL = {"zero", "copy", "preprocess_state", "prepare_attn"}
COMPUTE = ("zero", "copy", "prepare_attn", "preprocess_state", "forward", "sample", "postprocess_state")


def steps_of(events):
    """Worker events per step: everything between two `schedule`s, consecutive repeats merged."""
    steps = []
    for e in events:
        if e == "schedule":
            steps.append([])
        elif e != "update_from_output" and steps and steps[-1][-1:] != [e]:
            steps[-1].append(e)
    return steps


def engine_order(events):
    return [e for e in events if e in ("schedule", "update_from_output")]


# --- vLLM ------------------------------------------------------------------------------------
def _runner(log, connector, sync):
    """A `GPUModelRunner` with only what `execute_model` and `sample_tokens` touch. A new attribute in an
    upgrade raises AttributeError here."""
    note = lambda name, ret=None: lambda *a, **k: (log.append(name), ret)[1]
    r = object.__new__(MR.GPUModelRunner)
    mock = MagicMock
    r.draft_tokens_handler, r.eplb, r.step_timing, r.ec_connector = mock(), mock(), mock(), mock()
    r.block_tables = SimpleNamespace(
        apply_staged_writes=lambda: None, gather_block_tables=note("prepare_attn", ()),
        compute_slot_mappings=lambda *a, **k: torch.zeros(1))
    r.ec_connector.no_forward.return_value = SimpleNamespace(ec_connector_output=None)
    r.pp_handler = r.pooling_runner = r.speculator = r.encoder_cache = r.aux_output_connector = None
    r.pcp_manager = r.lora_config = r.ubatch_runner = r.adaptive_verification = None
    r.sampler = mock()
    r.extensible_kv_cache = r.execute_model_state = r.model_config = None
    r.req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=None), num_computed_tokens_np=np_zeros(), prefill_len=SimpleNamespace(
            np=np_zeros()), num_computed_prefill_tokens=np_zeros(), last_sampled_tokens=None, all_token_ids=mock(),
        total_len=mock(), draft_tokens=None, req_id_to_index={}, prompt_len=mock())
    r.kv_block_zeroer = SimpleNamespace(zero_block_ids=note("zero"))
    r.kv_caches, r.replayssm_block_copy_tensors, r.attn_groups = [], (), []
    r.kv_cache_config = SimpleNamespace(num_blocks=4)
    r.observability_config = SimpleNamespace(cudagraph_metrics=False)
    r.cudagraph_manager, r.vllm_config = None, mock()
    r.parallel_config = SimpleNamespace(data_parallel_size=1, data_parallel_rank=0)
    r.dcp_size, r.num_speculative_steps, r.decode_query_len = 1, 0, 1
    r.is_encoder_decoder = r.uses_inputs_embeds = False
    r.is_first_pp_rank = r.is_last_pp_rank = True
    r.use_aux_hidden_state_outputs = False
    r.main_stream = r.output_copy_stream = r.check_ep_fault = None
    r.model = MagicMock(side_effect=lambda **kw: (log.append("forward"), torch.zeros(1))[1])
    batch = SimpleNamespace(
        input_ids=torch.zeros(1), positions=torch.zeros(1), num_tokens=1, num_reqs=1, num_reqs_after_padding=1,
        num_tokens_after_padding=1, is_padding=False, idx_mapping=torch.zeros(1), idx_mapping_np=np_zeros(),
        query_start_loc=torch.zeros(2), req_ids=["r"], num_draft_tokens_per_req=None, has_prefill=False, query_start_loc_np=np_zeros())
    r.gather_batch_req_state = lambda *a: (SimpleNamespace(
        num_tokens=1, decode_graph_eligible=True), None)
    r.prepare_inputs = lambda *a: batch
    r.model_state = SimpleNamespace(
        preprocess_state=note("preprocess_state"), prepare_attn=lambda *a, **k: {},
        prepare_inputs=lambda *a: {}, postprocess_state=note("postprocess_state"), supports_mm_inputs=False,
        post_update_done=lambda sampled: False)
    r.sample = note("sample", (SimpleNamespace(sampled_token_ids=torch.zeros(1)), torch.ones(1), torch.zeros(1)))
    r.prompt_logprobs_worker = mock()

    r.kv_connector = KVC.NO_OP_KV_CONNECTOR
    if connector:
        worker_cls, methods = CONNECTORS[connector]

        class Worker:
            def __getattr__(self, name):
                if name in ("register_kv_caches", "take_failed_recving"):
                    return lambda *a, **k: set()
                # Anything else vLLM starts calling is a new step of the order: fail.
                assert name in methods and hasattr(worker_cls, name), f"unknown connector call {name}"
                ret = (set(), {"r"}) if name == "get_finished" else None
                return note(name, ret)

        if connector == "OffloadingConnector":
            conn = object.__new__(OffloadingConnector)
            conn.connector_worker, conn._connector_metadata = Worker(), None
        else:
            conn = object.__new__(SimpleCPUOffloadConnector)
            conn.worker_handler, conn._connector_metadata, conn.scheduler_manager = Worker(), None, None
        conn.get_block_ids_with_load_errors = conn.get_kv_connector_stats = lambda: None
        conn.get_kv_connector_kv_cache_events = lambda: None
        conn.set_host_xfer_buffer_ops = lambda ops: None
        config = SimpleNamespace(kv_transfer_config=None, model_config=None,
                                 parallel_config=SimpleNamespace(pipeline_parallel_size=1))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(KVC, "get_kv_transfer_group", lambda: conn)
            for name in ("requires_kv_delivery", "has_unordered_loads", "supports_polling"):
                mp.setattr(type(conn), name, False, raising=False)
            if vllm035.MAIN:
                mp.setattr(KVC, "create_kv_checksum_worker", lambda *a: None)
                r.kv_connector = KVC.ActiveKVConnector(config, None, {}, None)
            else:
                r.kv_connector = KVC.ActiveKVConnector(config, {})
    return r


def np_zeros():
    import numpy
    return numpy.zeros(4, dtype=numpy.int64)


def _scheduler_output(connector, sync, tokens):
    metadata = None
    if connector == "OffloadingConnector":
        metadata = OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=None)
    elif connector:
        metadata = object.__new__(SimpleCPUOffloadMetadata)
    return SimpleNamespace(
        finished_req_ids=set(), preempted_req_ids=set(), scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[], new_block_ids=[]),
        new_block_ids_to_zero=[1], kv_cache_block_copies=[(1, 2)], num_scheduled_tokens={"r": tokens},
        total_num_scheduled_tokens=tokens, has_sync_kv_loads=sync, has_pending_kv_transfers=True,
        kv_connector_metadata=metadata, aux_output_connector_metadata=None, scheduled_encoder_inputs={},
        encoder_input_updates={}, skip_drafts=False, num_spec_tokens_to_schedule=0,
        pending_structured_output_tokens=False, has_structured_output_spec_decode=False)


def vllm_order(connector=None, sync=False, tokens=1, async_sched=False, steps=1):
    """Run `steps` engine steps and return the recorded events."""
    log = []
    runner = _runner(log, connector, sync)
    out = _scheduler_output(connector, sync, tokens)

    class Future:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

    def take(output):
        if output is not None and getattr(output, "take_kv_transfer_results", None):
            output.take_kv_transfer_results(output.model_runner_output)
        return output

    def call(method, non_block, arg):
        value = method(arg)
        return Future(value) if non_block else value

    core = object.__new__(EngineCore)
    core.scheduler = SimpleNamespace(
        has_requests=lambda: True, should_schedule=lambda: True,
        schedule=lambda *a: (log.append("schedule"), out)[1], get_grammar_bitmask=lambda o: None,
        update_from_output=lambda o, m: (log.append("update_from_output"), {})[1])
    core.model_executor = SimpleNamespace(
        execute_model=lambda o, non_block=False: call(runner.execute_model, non_block, o),
        sample_tokens=lambda g, non_block=False: call(runner.sample_tokens, non_block, g))
    core.batch_queue, core.batch_queue_size, core.deferred_step = deque(maxlen=2), 2, None
    core.num_executed_steps, core.is_mm_encoder_only, core.is_pooling_model = 0, False, False
    core._should_throttle_prefills = lambda: False
    core.log_error_detail = lambda o: contextlib.nullcontext()
    core._wait_for_output = lambda f: take(f.result())
    core._wait_for_new_request = lambda q: False
    core._process_aborts_queue = lambda: None
    core._untimed_iteration_details = lambda o: None
    core._attach_iteration_details = core._attach_weight_version = lambda *a: None

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MR, "copy_kv_cache_blocks_inplace", lambda *a: log.append("copy"))
        mp.setattr(MR, "dispatch_cg_and_sync_dp", lambda *a, **k: (SimpleNamespace(
            num_tokens=1, num_reqs=1, cg_mode=MR.CUDAGraphMode.NONE, num_ubatches=1, num_active_loras=0), None))
        mp.setattr(MR, "set_forward_context", lambda *a, **k: contextlib.nullcontext())
        mp.setattr(KVC, "set_forward_context", lambda *a, **k: contextlib.nullcontext())
        mp.setattr(KVC, "get_forward_context", lambda: None)
        mp.setattr(MR, "build_slot_mappings_by_layer", lambda *a: {})
        mp.setattr(MR, "AsyncOutput", lambda **kw: SimpleNamespace(**kw))
        mp.setattr(MR, "post_update", lambda *a: None)
        for _ in range(steps):
            (core.step_with_batch_queue if async_sched else core.step)()
    return log


# --- the harness -----------------------------------------------------------------------------
def harness_order(monkeypatch, spec, tier="fast"):
    """The events of one real run, and each step's (connector, sync loads, has tokens)."""
    log, kinds = [], []

    def hook(owner, name, label=None):
        orig = getattr(owner, name)

        def wrapped(*a, **k):
            log.append(label or name)
            return orig(*a, **k)

        monkeypatch.setattr(owner, name, wrapped)

    connector = spec["profile"].get("offload", {}).get("connector")
    if "offload" in spec["profile"]:
        connector = connector or "SimpleCPUOffloadConnector"
        worker_cls, methods = CONNECTORS[connector]
        for name in methods:
            hook(worker_cls, name)
        # Run device work as it is queued, so the log is the order it was put on the streams.
        launch = offload.Timeline.launch

        def eager(self, stream, run):
            op = launch(self, stream, run)
            self.drain()
            return op

        monkeypatch.setattr(offload.Timeline, "launch", eager)

    if tier == "faithful":
        from idcheck import faithful as F

        hook(MR, "copy_kv_cache_blocks_inplace", "copy")
        hook(F.WU.KVBlockZeroer, "zero_block_ids", "zero")
        hook(F.BlockTables, "gather_block_tables", "prepare_attn")
        hook(F.MambaHybridModelState, "preprocess_state")
        hook(F.DefaultModelState, "preprocess_state")
        hook(F.FaithfulWorker, "postprocess", "postprocess_state")
    else:
        hook(R.Oracle, "zero", "zero")
        hook(R.Oracle, "copy", "copy")
        hook(R.Oracle, "copy_state", "preprocess_state")
        hook(worker, "postprocess", "postprocess_state")
    execute = worker.execute

    def forward(plan, *a, **k):
        if not plan.rows:
            return execute(plan, *a, **k)
        log.append("forward")
        sampled = execute(plan, *a, **k)
        log.append("sample")
        return sampled

    monkeypatch.setattr(worker, "execute", forward)

    for cls in (R.vllm035.Scheduler, async_scheduler()):
        if "schedule" not in cls.__dict__ and cls is not R.vllm035.Scheduler:
            continue
        schedule = cls.schedule

        def scheduled(self, *a, _orig=schedule, **k):
            out = _orig(self, *a, **k)
            log.append("schedule")
            kinds.append((connector, out.has_sync_kv_loads, bool(out.total_num_scheduled_tokens)))
            return out

        monkeypatch.setattr(cls, "schedule", scheduled)
    for cls in (R.vllm035.Scheduler, async_scheduler()):
        if "update_from_output" not in cls.__dict__:
            continue

        def updated(self, *a, _orig=cls.update_from_output, **k):
            log.append("update_from_output")
            return _orig(self, *a, **k)

        monkeypatch.setattr(cls, "update_from_output", updated)

    res = R.run(spec, tier=tier)
    monkeypatch.undo()
    assert res["status"] in ("clean", "violation"), res
    return log, kinds


def async_scheduler():
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    return AsyncScheduler


def mismatches(log, kinds, cache={}):
    """Harness steps whose order is not vLLM's, and the vLLM events no harness step produced."""
    bad, seen, expected_all = [], set(), set()
    for i, (got, (connector, sync, tokens)) in enumerate(zip(steps_of(log), kinds)):
        key = (connector, sync, tokens)
        if key not in cache:
            cache[key] = steps_of(vllm_order(connector, sync, int(tokens)))[0]
        expected = [e for e in cache[key] if e not in CONDITIONAL or e in got]
        expected_all |= set(cache[key])
        seen |= set(got)
        if got != expected:
            bad.append((i, key, dict(harness=got, vllm=expected)))
    return bad, expected_all - seen


# --- tests -----------------------------------------------------------------------------------
# model, seeds, async
CASES = [("hybrid", (0, 1, 2), False), ("hybrid", (0, 1), True), ("offload-hybrid", (0, 1, 2), True),
         ("offload", (0, 1), False), ("offloading-hybrid-sync", (0, 1, 2, 3, 4), False),
         ("offloading-hybrid-sync", (0, 1), True), ("offloading", (0, 1), True)]


@pytest.mark.parametrize("connector,sync,tokens", [
    (c, s, t) for c in (None, *CONNECTORS) for s in (False, True) for t in (1, 0)
    if not s or c == "OffloadingConnector"])
def test_vllm_order_has_every_expected_call(connector, sync, tokens):
    """Fail closed: an upgrade that drops or renames a hooked call shows up here, not as a shorter order."""
    got = set(steps_of(vllm_order(connector, sync, tokens))[0])
    expected = {"zero", "copy"} | (set(COMPUTE) if tokens else set())
    expected |= set(CONNECTORS[connector][1]) if connector else set()
    assert got == expected


@pytest.mark.parametrize("tier", ["fast", "faithful"])
def test_harness_step_order_is_vllms(monkeypatch, tier):
    seen = {}  # connector -> events compared
    for model, seeds, async_sched in CASES:
        for seed in seeds:
            spec = R.spec_for_seed(seed, model=model, variant="fix:73405", async_sched=async_sched)
            log, kinds = harness_order(monkeypatch, spec, tier)
            bad, _ = mismatches(log, kinds)
            assert not bad, (tier, model, seed, async_sched, len(bad), bad[0])
            seen.setdefault(kinds[0][0], set()).update(log)
    # Every call vLLM makes was compared at least once. (No OffloadingConnector workload does copy-on-write,
    # so `copy` is compared without a connector and with SimpleCPUOffload.)
    missing = set(COMPUTE) - set().union(*seen.values()) - ({"prepare_attn"} if tier == "fast" else set())
    assert not missing, missing
    for connector, (_, methods) in CONNECTORS.items():
        assert not set(methods) - seen[connector], (connector, set(methods) - seen[connector])


@pytest.mark.parametrize("async_sched", [False, True])
def test_scheduler_sees_completions_where_vllm_delivers_them(monkeypatch, async_sched):
    """`schedule` against `update_from_output`. The worker's execute of step k+1 against the update of step k
    is not ordered in vLLM (two processes), so it is not compared."""
    theirs = engine_order(vllm_order(async_sched=async_sched, steps=6))
    spec = R.spec_for_seed(0, model="offload", variant="fix:73405", async_sched=async_sched)
    ours = engine_order(harness_order(monkeypatch, spec)[0])
    assert len(theirs) >= 8
    assert ours[:len(theirs)] == theirs


@pytest.mark.parametrize("tier", ["fast", "faithful"])
def test_the_check_fails_on_the_old_order(monkeypatch, tier):
    """The order Stage 6b found wrong: the connector's sync load ahead of the Mamba pre-copy."""
    split = R._split_prepare
    pre = R._offload_step

    def load_first(s, off, out, plan, compute, faithful, planner):
        held = []
        monkeypatch.setattr(R, "_split_prepare", lambda o, p, c, f: held.append((o, p, c, f)) or c)
        pre_forward = off.pre_forward

        def pre_forward_then_prepare(*a, **k):
            pre_forward(*a, **k)
            split(*held.pop())

        off.pre_forward = pre_forward_then_prepare
        try:
            return pre(s, off, out, plan, compute, faithful, planner)
        finally:
            off.pre_forward = pre_forward

    # Has a sync load with a pre-copy. main disables sync loads on Mamba (#72696), so it needs that undone.
    spec = R.spec_for_seed(4, model="offloading-hybrid-sync",
                           variant="fix:73405,revert:72696" if vllm035.MAIN else "fix:73405")
    with monkeypatch.context() as mp:
        mp.setattr(R, "_offload_step", load_first)
        log, kinds = harness_order(mp, spec, tier)
    bad, _ = mismatches(log, kinds)
    assert bad
    # A step with a sync load and a Mamba pre-copy: the harness loads first, vLLM copies first.
    swapped = [s for _, (_, sync, _), s in bad if sync and "preprocess_state" in s["harness"]]
    assert swapped, bad[0]
    for s in swapped:
        assert s["harness"].index("start_kv_transfers") < s["harness"].index("preprocess_state")
        assert s["vllm"].index("preprocess_state") < s["vllm"].index("start_kv_transfers")
