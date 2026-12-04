"""Qwen4 MoE (``Qwen/Qwen4-35B-A3B`` and ``Qwen/Qwen4-35B-A3B-FP8``) for poros.moe.

- ``config``: the text configuration, read from the released config.json.
- ``modeling``: the text decoder Poros carries (text only; skips vision and MTP), from the
  official Apache-2.0 implementation in transformers 5.26 (NOTICE).
- ``codec``: checkpoint tensor mapping (BF16 and Block-128x128 FP8) and decoders.
- ``formats``: how a run holds the experts (``released`` FP8 vs ``nf4``).
- ``ple``: zero-VRAM Per-Layer N-gram Embedding (PLE / engram) pre-gather store.
"""
