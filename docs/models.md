# Models

Poros supports a model by its family, the `model_type` in its `config.json`. A supported family
trains with no extra flag; any other can still train, one run at a time, with no guarantee:

```bash
poros check Qwen/Qwen2.5-7B     # is its family supported? exits 0 when it is
poros models                    # the models Poros names, with recipes certified here
```

## Supported families

| Family | `model_type` | Kind |
|---|---|---|
| Qwen2.5, DeepSeek-R1-Distill-Qwen | `qwen2` | dense |
| Qwen3 | `qwen3` | dense |
| Qwen3.5, Qwen3.6, Qwen3.8 | `qwen3_5`, `qwen3_5_text` | dense |
| Gemma 3 | `gemma3`, `gemma3_text` | dense |
| Gemma 4 (not E2B and E4B) | `gemma4`, `gemma4_text` | dense |
| Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B; validated on Linux with an NVIDIA GPU; on a Mac, trains without `--unvalidated`, 16 GB M4 row `checked` at 256-token rows; its text model trains and its vision tower does not; [what it needs](#memory-and-speed)) | `muse_glimmer` | dense |
| Qwen3-MoE (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B) | `qwen3_moe` | MoE |
| Qwen3.5 / 3.6 MoE (Qwen3.6-35B-A3B) | `qwen3_5_moe`, `qwen3_5_moe_text` | MoE |
| Gemma 4 MoE (gemma-4-26B-A4B) | `gemma4_moe` | MoE |
| OLMoE | `olmoe` | MoE |
| Qwen2-MoE (Qwen1.5-MoE-A2.7B) | `qwen2_moe` | MoE |
| DeepSeek-V2 (DeepSeek-V2-Lite) | `deepseek_v2` | MoE |
| Inkling 2 (Inkling-2-Mini; validated on Linux with an NVIDIA GPU, where a machine with 32 GB of RAM trains it at default settings on a 24 GB card; on a Mac, trains without `--unvalidated`, 16 GB M4 row `checked` at 128-token rows) | `inkling2_loop`, `inkling2_loop_text` | MoE |
| Qwen4 MoE (Qwen4-35B-A3B-FP8, validated on Linux with an NVIDIA GPU on a 24 GB card with its per-layer embedding table kept on disk and no remote code, and on a Mac without `--unvalidated`, `checked` on a 16 GB M4 at 128-token rows; Qwen4-35B-A3B (BF16) shares the same shapes and has not been measured) | `qwen4_moe`, `qwen4_moe_text` | MoE |

[MoE models](moe.md) says what differs for MoE. A Gemma 4 MoE's `config.json` says `gemma4`;
`enable_moe_block` tells it apart. Gemma 4 E2B and E4B are refused before the download: their
layers take per-layer inputs the block forward does not pass.

## Ask about a model

A family is supported, marked `validated`, once a maintainer has checked it on a CUDA GPU
([Reproducibility](training.md#reproducibility)).
`poros check` reads `config.json` without torch, from a catalog name, Hub id, folder or
`config.json`; a catalog model is answered offline too, noting a gated repository.

| `poros check` says | Means | Exit |
|---|---|---|
| `validated` | the family is supported | 0 |
| `user_asserted` | you registered it; it runs with no guarantee | 4 |
| `target` | known, not checked; `--unvalidated` trains it | 4 |
| `not-in-registry` | unknown; `--unvalidated` trains it where a flag can | 4 |
| `unsupported` | no flag trains this variant; the reason says why | 4 |
| `could-not-resolve` | no `config.json` could be read: offline, gated, or not found | 2 |
| `not-on-this-device` | this Mac has no settings for the model | 4 |

With `--json`, `entry` is the route (`dense` or `moe`) and `next` the step after. `poros models`
marks each model `validated` (checked whole or on its leading layers), `measured` (a run of it was
measured, but it was not checked), `same shapes as <model>` (an Instruct of a checked or measured
base; its own weights unchecked) or `none`.

## Any other model

Five steps take a model from unknown to supported. Each command's `next` names the following one, and no `next` carries a consent flag: say what a
step will run before you add `--unvalidated`.

| Step | Command | Says |
|---|---|---|
| 1 | `poros arch <model>` | from the config alone: its family, its layers, and whether any flag trains it |
| 2 | `poros arch try <model>` | on the CPU: a tiny random copy, streamed, against the model's own forward and backward |
| 3 | `poros train <model> --data <file> --unvalidated` | trains it, this run alone, no guarantee |
| 4 | `poros prove <model> --unvalidated` | on a CUDA GPU: the two checks a supported family passes; a pass writes a pack |
| 5 | an architecture request issue with the pack | a maintainer reruns the checks and adds the family |

`train <model> --data <file> --unvalidated` trains the family at any step. Its results say
`support: user_asserted`, `runs continue` keeps the flag, and no stored Hub token is sent.

No flag trains a repository that needs its own code, an FP8, I8 or U8 release, a gated repository, a `model_type` this install has no class for, or, on a
GPU, an unsupported MoE family: each is refused with `E_ARCH_UNSUPPORTED`, saying why.

**`arch try`** builds a tiny random model from the real config and checks, on the CPU, the route
this machine trains on: off a Mac within 1e-4 of the same PEFT model in fp32, on a Mac for exact
equality. `first_difference` names where they part. It checks the plumbing, not NF4.

**`prove --unvalidated`** runs two checks on this machine's CUDA GPU, where the GPU must hold
the whole model. One compares the streamed NF4 load with the standard load (a sha256 over every tensor), the
other streamed (block 4) with resident training: losses, adapter gradients, adapter weights and Adam
state under `torch.equal` at every step. `--steps` is 20 (the full procedure, 200). It prints
`poros.prove_gates.v1` (`passed`, each check's numbers, `differs` as `{surface, step, tensor}`,
earliest first) and exits 0 on a pass, 1 on a difference.

**The pack.** A pass writes `~/.poros/validation/<model_type>-<stamp>/`: `load_gate.jsonl`,
`parity.jsonl`, `receipt.json`, a `README.md` with how to reproduce it, and `registry_line.txt`,
the line for `_ARCHITECTURES` in `poros/core/arch_registry.py`. It holds no path, host or user of
the machine, and `submit` says where each file goes. Poros never marks a family validated itself:
a maintainer runs the checks on their own card. To ask for a family, attach the pack to an
architecture request ([Contributing](https://github.com/Caistro-Labs/poros/blob/main/CONTRIBUTING.md)).

## From Python

`blockwise_arch_check: "warn"` trains an unsupported family with a warning; `"off"` skips the
check. `poros.register_architecture("phi3")` or `POROS_USER_ASSERTED_ARCHS="phi3,starcoder2"` makes
a family `user_asserted`; [Model families](api.md#model-families) lists the registry functions. On
a Mac, see [A model Poros has not validated](mac.md#a-model-poros-has-not-validated).

## Memory and speed

Every table entry is a measured `poros train` run from the benchmark logs, with no estimates. In the
Setting column, `defaults` means plain `poros train MODEL --data FILE` at the row length shown
(`--seq-len` sets it), recipe `name` refers to a
built-in recipe from `poros recipes`, and `linear_attention=kernel` marks a run that set the kernel
by name. GPU
memory shows peak memory allocated by the run (rounded up to one decimal place as Poros prints it),
while System RAM shows peak host RAM and appears as a dash on Macs where memory is shared. NVIDIA
runs train 8 rows per update, while most Mac runs train 1.

<!-- table:measured-start -->
### Qwen/Qwen2.5-0.5B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 2.3 | - | 0.7 | 1 |

### Qwen/Qwen2.5-0.5B-Instruct

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| RTX 4060 Laptop (8 GB) | 256 | recipe `first-run` | 1.3 | 2.5 | 1.4 | 8 |
| M4 Mac (16 GB) | 256 | recipe `mac-first-run` | 2.3 | - | 0.7 | 1 |
| RTX 4090 (24 GB) | 256 | recipe `first-run` | 1.3 | 2.5 | 2.3 | 8 |

### Qwen/Qwen2.5-7B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 4.2 | - | 5.7 | 1 |

### Qwen/Qwen2.5-7B-Instruct

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | recipe `mac-7b` | 4.4 | - | 5.6 | 1 |
| M4 Mac (16 GB) | 512 | recipe `mac-prefer` | 6.4 | - | 18.9 | 1 |
| M4 Mac (16 GB) | 512 | recipe `mac-support` | 5.4 | - | 10.0 | 1 |
| M4 Mac (16 GB) | 512 | recipe `mac-voice` | 5.4 | - | 9.9 | 1 |
| RTX 4090 (24 GB) | 512 | recipe `prefer` | 7.4 | 7.3 | 3.5 | 8 |
| RTX 4090 (24 GB) | 512 | recipe `support` | 6.4 | 7.2 | 2.9 | 8 |
| RTX 4090 (24 GB) | 512 | recipe `voice` | 6.4 | 7.3 | 2.9 | 8 |

### Qwen/Qwen2.5-32B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 7.2 | - | 29.3 | 1 |

### Qwen/Qwen2.5-32B-Instruct

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | recipe `mac-32b` | 7.2 | - | 17.9 | 1 |
| RTX 4090 (24 GB) | 512 | recipe `big-32b` | 11.2 | 19.2 | 8.3 | 8 |

### Qwen/Qwen2.5-72B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 11.4 | - | 70.5 | 1 |
| M4 Mac (16 GB) | 256 | defaults | 11.4 | - | 90.3 | 1 |

### Qwen/Qwen2.5-72B-Instruct

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | recipe `mac-72b` | 11.4 | - | 41.0 | 1 |
| RTX 4090 (24 GB) | 512 | recipe `big-72b-fast` | 18.3 | 42.9 | 15.8 | 8 |
| RTX 4090 (24 GB) | 512 | recipe `big-72b` | 11.9 | 45.1 | 19.5 | 8 |

### Qwen/Qwen3-0.6B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 2.4 | - | 1.0 | 1 |

### Qwen/Qwen3-32B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 7.3 | - | 31.3 | 1 |

### Qwen/Qwen3.5-4B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 5.8 | - | 4.6 | 1 |

### Qwen/Qwen3.8-27B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 8.4 | - | 27.2 | 1 |
| RTX 4090 (24 GB) | 1024 | defaults | 18.5 | 19.9 | 21.7 | 8 |
| RTX 4090 (24 GB) | 2048 | defaults | 12.5 | 26.9 | 50.0 | 8 |
| RTX 4090 (24 GB) | 2048 | `linear_attention=kernel` | 8.7 | 26.9 | 44.1 | 8 |

### google/gemma-3-1b-pt

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 3.6 | - | 1.2 | 1 |

### google/gemma-3-27b-pt

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 5.3 | - | 27.5 | 1 |

### google/gemma-4-31B-it

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 5.9 | - | 31.9 | 1 |

### meta-models/Muse-Glimmer-1.5-30B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 256 | defaults | 9.7 | - | 14.4 | 1 |
| M4 Mac (16 GB) | 512 | defaults | 8.6 | - | 22.8 | 1 |
| M4 Mac (16 GB) | 1024 | defaults | 8.7 | - | 51.3 | 1 |
| RTX 4090 (24 GB) | 1024 | defaults | 12.8 | 20.6 | 4.8 | 8 |
| RTX 4090 (24 GB) | 2048 | defaults | 13.1 | 35.1 | 22.7 | 8 |

For a card not listed, `poros train MODEL --data <file>` checks the run on your card before anything downloads. The runs are in the [benchmark logs](https://github.com/Caistro-Labs/poros-benchmarks).
<!-- table:measured-end -->

## Next

- [MoE models](moe.md): how experts load, stream and train.
- [Python API](api.md): the registry functions and every other public name.
- [Other models and settings](other-models.md): try a model, then change any setting of its run.
