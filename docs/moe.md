# MoE models

A mixture-of-experts (MoE) model has many expert networks in each layer and sends each token to a
few of them. MoE models train with the same commands, configs and Python as dense ones.

```bash
poros train qwen3-30b-a3b-instruct-2507 --data chats.jsonl
poros train qwen3-30b-a3b-instruct-2507 --data chats.jsonl --store ssd   # experts on an SSD
```

`poros check <model> --json` says `"entry": "moe"` for a model that takes the MoE route.
[Supported families](models.md#supported-families) lists the MoE families.

## How it trains

- **Load.** Poros reads the checkpoint shard by shard and quantizes each expert to NF4 as it reads
  it, so the bf16 experts are never all in memory at once. The result has the same bytes as a full
  load followed by quantization.
- **Train.** The NF4 experts wait in host RAM, or on an SSD, and stream to the GPU expert by
  expert; the other layers stay bf16 and stream by block. LoRA trains every routed expert's
  `gate_up_proj` and `down_proj`. By default it also trains the attention, the linear attention
  (Gated DeltaNet), Qwen4's hyper-connections, the shared expert and any dense MLP layer. The
  router is never trained.
- **Choosing the layers.** `lora_target_modules` picks the layers beside the experts. Unset is the
  default above. `experts` trains the experts alone. A list of names,
  such as `[q_proj, k_proj, v_proj, o_proj]`, trains the experts and the linears whose names end
  with one of them. A name that matches nothing is refused. Inkling 2 Mini trains its experts
  and attention and takes no `lora_target_modules`. Each extra layer adds time to an update;
  `experts` is the fastest choice. On a Mac, a MoE model other than Inkling 2
  Mini still trains its experts alone, and a list is refused there.
- **Optimizer.** The expert adapters are bf16, where plain AdamW drops an update smaller than a
  weight's last bit. Poros steps them with its own AdamW: each update is computed in fp32 from
  the weight and a remainder kept beside it, and the remainder and both moments are rounded up
  or down by bits keyed to the seed, the step and the tensor, so two runs of one config round
  the same way. Each checkpoint records the rule in `optimizer.json`.
- **Expert cache.** On `path: fast`, after the first step, the experts kept on the GPU grow to what
  it leaves free, less the larger of 3 GiB and a fifth of the GPU memory (VRAM) the run could hold
  (`POROS_MOE_CACHE_HEADROOM` sets the fraction). `moe_expert_cache_gib` caps it. On
  `path: efficient` it holds one layer. The cache decides when bytes move.
- **Compute.** On CUDA the experts run as fused Triton kernels over each expert's exact rows
  (`moe_expert_compute: fused`), a micro-batch at a time, so they suit larger micro-batches
  (`per_device_batch_size: 8`, `gradient_accumulation_steps: 1`). Gemma 4 MoE's GELU experts take
  the reference compute.
- **Export.** `poros export` merges one expert at a time on the CPU, so it needs no GPU. On CUDA
  `--format adapter` writes Poros's own format, which loads with `poros.Run.open`; a Hub push
  carries its weights. `--format merged` gives a model any server loads.

[The SSD expert store](streaming.md#the-ssd-expert-store) keeps the experts in a file on an SSD
instead of host RAM, and says when to pick it and `path=fast+cache`.

## Store plugins

An installed package can add an expert store by registering a `poros.stores.StorePlugin` in the
`poros.stores` entry-point group:

```toml
[project.entry-points."poros.stores"]
mystore = "my_package.poros_plugin:STORE"
```

Select it with `--store mystore:/path`, `store: mystore`, or `store="mystore"`. Its `load_model`
returns the model with the store on `model._poros_moe_store`, as
`poros.moe.load.load_moe_streamed` does. The store must keep expert data immutable and make
`load_slice` a pure byte copy; showing [Reproducibility](training.md#reproducibility) holds on its
bytes is the plugin's job. A store no installed package provides is refused before anything loads,
naming `store_package` when the config sets it.

## Limitations

- **Families.** On a GPU, a MoE family that is not supported is refused, even with
  `--unvalidated`. Load DeepSeek-V2 without `trust_remote_code`.
- **Adapters.** `lora_bias` is refused before anything loads, and so is `block_size` on a GPU.
  `lora_target_modules` cannot name `lm_head` or `embed_tokens` on a MoE model.
- **Out of memory.** A MoE run takes no `block_size`. If it runs out of memory, use
  `path=sequential` or a shorter `--seq-len`.
- **Settings.** `torch_dtype: float16`, an `adam_epsilon` under 2^-39 / sqrt(1 - beta2) (5.75e-11
  at the default beta2) and a learning rate above 1 are refused before anything loads.
- **Inkling 2 Mini on Linux and Mac.** Poros supports and validates
  `thinkingmachines/Inkling-2-Mini` on Linux with an NVIDIA GPU, so
  `poros train thinkingmachines/Inkling-2-Mini --data FILE` runs with no extra flag. It trains the
  text part and skips both the vision part and the extra multi-token prediction head. It always
  uses the `sequential` path, and asking for `fast` or `efficient` stops before download with
  `E_CONFIG`. On a 24 GB card at default settings, a machine with 32 GB of system RAM trains it
  without swapping. Before downloading, Poros checks free system RAM, as explained in
  [Host RAM](training.md#host-ram). If memory is too low, it refuses and suggests keeping the
  experts in a file on a local SSD with `--store ssd:/path`, which uses far less RAM but runs much
  slower. On a Mac, it trains without opting into unvalidated models (`--unvalidated`) and appears
  in `poros models`. On a 16 GB M4 Mac its catalog grade is `checked`, not `validated`: repeated
  runs matched, but full validation has not run on a Mac. Measurements on a 16 GB M4 cover
  128-token rows, while 512-token rows train unmeasured at the edge of memory. Other Macs use
  settings derived from the 16 GB M4, and Poros refuses 8 GB Macs because the model is too large.
- **Inkling 2 Mini on cards with less free memory.** When you leave the manual expert cache limit
  (`moe_expert_cache_gib`) unset, Poros sizes the expert cache to the GPU memory that is free. It
  plans these runs from measured runs at 512 and 1,024 tokens on an RTX 4090 with part of its
  memory in use. Poros has no measured runs on a real 16 GB or 12 GB card yet, so it plans other
  GPU models from an estimate. If a card has too little free memory, Poros refuses the run before
  download. On a card that is not fully free, rows longer than 1,024 tokens (such as
  `--seq-len 4096`) have not been measured, so Poros plans from an estimate and prints a warning.
- **Inkling 2 Mini attention.** Long rows need less GPU memory on NVIDIA GPUs because the attention
  kernel never builds the full tokens-by-tokens matrix, and it turns on automatically after a card
  check. Training matches standard attention: over 100 updates, loss fell the same way and its
  difference averaged about a tenth of standard attention's run-to-run noise. Force it on or off
  with `POROS_INKLING_ATTENTION=fused` or `=eager` (a resume or eval keeps its checkpoint's choice).
- **Qwen4-35B-A3B.** The FP8 checkpoint is validated on Linux NVIDIA with no remote code (`qwen4`,
  `qwen4-35b`; the BF16 checkpoint shares the same shapes and has not been measured): run
  `poros train Qwen/Qwen4-35B-A3B-FP8 --data FILE`. It trains the text part (skipping vision and
  the draft head) and reads its per-layer embedding table from disk with no GPU memory on 24 GB.
  Both checkpoints default to 4-bit NF4 experts (`moe_expert_format: released` keeps FP8 on the FP8
  checkpoint), matching paths and resumes. Macs train without `--unvalidated` (`checked`, 16 GB M4).
- **Host RAM.** Without the SSD store the experts wait in host RAM: [Host
  RAM](training.md#host-ram).
- **Router aux loss.** A model whose config sets `output_router_logits` trains on the sequential
  path.
- **transformers 5.13 to 5.22.** The MoE route is tested on these; Poros installs 5.20 to 5.22.
  An older release is refused and a newer one warns.

## Memory and speed

Every table entry is a measured `poros train` run from the benchmark logs, with no estimates:
`defaults` means plain `poros train MODEL --data FILE`, and recipe `name` refers to a built-in
recipe from `poros recipes`. GPU memory shows peak memory allocated by the run (rounded up to one
decimal place as Poros prints it), while System RAM shows peak host RAM and appears as a dash on
Macs where memory is shared. MoE runs keep most experts in system RAM by default (or on an SSD with
`--store ssd:/path`), so the System RAM column matters as much as GPU memory. NVIDIA runs train 8
rows per update, while most Mac runs train 1.

<!-- table:measured-start -->
### Qwen/Qwen3-30B-A3B-Instruct-2507

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | recipe `mac-moe` | 9.1 | - | 18.5 | 1 |
| RTX 4090 (24 GB) | 256 | recipe `moe-30b-8gb` | 5.1 | 6.8 | 15.6 | 8 |
| RTX 4090 (24 GB) | 512 | recipe `moe-30b-ssd` | 19.1 | 10.1 | 4.2 | 8 |
| RTX 4090 (24 GB) | 512 | recipe `moe-30b` | 8.3 | 19.8 | 4.6 | 8 |

### Qwen/Qwen3-Coder-30B-A3B-Instruct

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 7.9 | - | 23.4 | 1 |

### Qwen/Qwen1.5-MoE-A2.7B

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 4.3 | - | 9.9 | 1 |

### allenai/OLMoE-1B-7B-0924

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 4.2 | - | 3.9 | 1 |

### deepseek-ai/DeepSeek-V2-Lite

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 4.2 | - | 10.6 | 1 |

### google/gemma-4-26B-A4B-it

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 7.4 | - | 20.7 | 1 |

### thinkingmachines/Inkling-2-Mini

| Card | Row length | Setting | GPU memory (GiB) | System RAM (GiB) | Seconds per update | Rows per update |
|---|---|---|---|---|---|---|
| M4 Mac (16 GB) | 128 | defaults | 10.4 | - | 30.0 | 1 |
| RTX 4090 (24 GB) | 512 | defaults | 16.3 | 19.9 | 12.0 | 8 |
| RTX 4090 (24 GB) | 1024 | defaults | 15.3 | 20.5 | 16.9 | 8 |

For a card not listed, `poros train MODEL --data <file>` checks the run on your card before anything downloads. The runs are in the [benchmark logs](https://github.com/Caistro-Labs/poros-benchmarks).
<!-- table:measured-end -->

## Next

- [Streaming and memory](streaming.md): where the experts wait, and which path to pick.
- [Training](training.md): objectives, data, checkpoints and what fits.
