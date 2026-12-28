"""vLLM 0.35's block-key function, captured before any variant patches it. Reference side only.

Pinned per engine version: after an upgrade, a storm of `unknown-key` means the hash scheme changed.
"""
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils as KU

_ORIGINAL = KU.hash_block_tokens


def block_key(parent, tokens) -> bytes:
    return _ORIGINAL(sha256, parent, tokens, None)
