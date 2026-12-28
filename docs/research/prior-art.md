# Prior art and landscape (project 1: identity checker for inference-engine state)

Collected 2026-12-25. Sources were read through search and fetch tools: mostly abstracts, READMEs,
issue and PR pages. Check numbers against the primary source before citing them.

## Closest work

### KVGuard: a KV cache safety checker for LLM serving (arXiv 2611.06138, Nov 2026)
- <https://arxiv.org/abs/2611.06138>
- **Shadow record:** one per physical block, holding a per-request permission list (read or write)
  and an initialisation bit per entry. The bit is set on a kernel write and cleared when the block
  is reallocated.
- **Five checks:**
  - C1: alloc, share and free preconditions.
  - C2: CPU block table against permissions.
  - C3: GPU block table equals the CPU block table.
  - C4: in-kernel lookup stays within the request's row and range.
  - C5: in-kernel access checks permission and initialisation.
- **Coverage:** async and overlap scheduling, CPU offload and P/D hooks, speculative decoding,
  hybrid SSM kernels.
- **Results:** 29 historical bugs replayed (vLLM and SGLang) and 8 new ones found (3 vLLM,
  5 SGLang). Overhead 3.0% and 7.4% TPOT. Run on one H100 with vLLM v0.32.0 and SGLang 0.5.22.
  No code repository link was seen.
- **Out of scope, in its own words:** cache-key correctness and hash collisions, auxiliary
  metadata, poisoning, side channels.
- **Gap for us:** data written in the current lifetime by a permitted writer, but describing the
  wrong history, passes C1–C5.

### Preserving provenance in shared KV caches (arXiv 2609.38706, Sep 2026)
- <https://arxiv.org/abs/2609.38706>
- Defines a "KV provenance contract": shared keys must be injective over adapter, weight
  precision, weight version, KV format and tenant salt.
- Differential checker for missing key fields, run offline on a CPU float32 model or store-side.
- Implemented for LMCache, the vLLM filesystem connector and SGLang HiCache.
- Reported: cross-adapter accuracy 0.94 → 0.64; salt is not bound by any audited vLLM connector.
- **Not covered:** preemption, async scheduling, speculative decoding, hybrid state, event orders.
  It says it is "not a discovery oracle for an unenumerated configuration space."

### llmkat: known-answer tests for serving engines (<https://github.com/sansblues/llmkat>)
- Hand-built checkpoints whose output is known in closed form: a pointer chase, and GDN layers
  holding an exact table in recurrent state. A run fails on any wrong token or a margin below
  30 nats.
- **Bugs found and fixed:**
  - #69989: block copies crash without pinned memory.
  - #70064: GDN ReplaySSM loses a one-token chunk update.
  - #70066: Mamba state cached under the wrong position (fix in PR #70068).
- **Historical bugs replayed:** #62865, #36580, #30931, #55766.
- Runs on a laptop RTX 3050 Ti. Fixed sweeps, no search. At fetch time it had 0 stars and
  16 commits.
- **Role for us:** GPU confirmation oracle, a precedent for the reference-model oracle, and a
  possible collaborator.

### vLLM's own mechanisms
- `kv_checksum`: a weighted-sum checksum per (block, layer, KV head) on P/D transfers only.
- PR #73790 (open, Dec 2026): snapshot-based hybrid prefix cache with 1,760 randomised test runs.
  If merged it changes the code our checker targets.
- `tests/v1/core/test_priority_scheduler_random.py`: a random fuzzer that checks only structural
  validity. It shipped in 0.35.0 alongside the #73405 bug.

### Other related papers (abstracts only)
- 2611.30720 (testing quantised KV-cache maintenance; cites the GRIEF fuzzer, whose design was not
  found).
- 2612.07778 (what a KV-cache trace must preserve for replay).
- 2605.24259 and 2606.01387 (Resident KV Claims; fail-closed lowering). Their claims vocabulary
  is close to ours.
- 2609.33477 (SuffixReplay), 2611.26020 (FrontierReplay), 2608.11231 (LinearKV).
- 2604.17249 and 2611.22243 (bit flips in shared KV blocks).

## Differentiation (what is still open)
- Identity and provenance key rules alone: published (2609.38706).
- Memory-safety shadow: published (KVGuard).
- Known-answer end-to-end tests: exist (llmkat; GPU; fixed sweeps).
- Open: **checking the engine's history claims at publish, ready and consume time, without a GPU,
  over searched event orders, with each finding labelled by whether a structural checker could
  have caught it.**

Project 2 notes: [project2-training-identity.md](project2-training-identity.md).
Bug corpus: [bug-corpus.md](bug-corpus.md).
