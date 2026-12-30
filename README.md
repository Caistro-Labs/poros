<img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/poros-banner.png" width="100%" alt="Poros. Fine-tune models bigger than your GPU.">

<p align="center">
<a href="https://github.com/Caistro-Labs/poros/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/badge-license.png" height="37" alt="license Apache-2.0"></a><a href="https://github.com/Caistro-Labs/poros/blob/main/docs/index.md"><img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/chip-docs.png" height="37" alt="docs"></a><a href="https://github.com/Caistro-Labs/poros/blob/main/paper/poros.pdf"><img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/chip-paper.png" height="37" alt="paper"></a>
</p>

Poros fine-tunes models that don't fit in your GPU's memory. The frozen 4-bit base waits in system RAM and streams through the GPU a block of layers at a time while the LoRA adapters train. On Linux with an NVIDIA GPU, or an Apple silicon Mac.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-cli-home-dark.webp">
  <img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-cli-home-light.webp" width="100%" alt="The start box of the poros session: the orange Caistro Labs mark beside 'poros, Fine-tune models bigger than your GPU. What are we training today?' and a menu: Start from a recipe /recipes, Set up your own run /train, Watch your runs /runs, Every command, Quit.">
</picture>
</p>

- **Bigger than your GPU.** On a 24 GB RTX 4090, train Qwen2.5-72B (41.4 GiB in 4-bit) at 13.5 GiB VRAM reserved, or Muse Glimmer 1.5 (26.5B text) with the card limited to 8 GB and the system RAM listed under Performance. On an 8 GB RTX 4060 Laptop, Qwen3-30B-A3B trains at 6.0 GiB.
- **Speech, music, image, and video.** The same install trains LoRA adapters for Whisper, MusicGen Small, FLUX.1, Wan 2.1, and others. On a Colab L4, Wan 2.1 1.3B (49 frames, 480p) trains at 6.17 GiB peak.
- **Apple silicon support.** On a 16 GB M4 Mac, Qwen2.5-72B trains from an external USB4 SSD at 11.4 GiB peak unified memory (187 GB of disk, 41.0 s on 128-token rows). Muse Glimmer 1.5 trains from an external SSD at 9.7 GiB and 13.8 s on 256-token rows.
- **Same adapter, streamed or resident.** Streaming changes no results: on a supported family, a dense model trains to the same adapter streamed as when it fits whole on the GPU. If a run won't fit, Poros tells you in seconds before the weights download.

## Quickstart

```
pip install poros-train
poros machine
poros train qwen2.5-0.5b-instruct --data chats.jsonl
poros export last --format merged
```

Python 3.11+ · Linux with an NVIDIA GPU (Ampere or newer) · Apple silicon Mac on macOS 14+

On a Mac, install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`, open a new terminal, then run `uv tool install --python 3.12 poros-train`. Macs train one row per step (SFT lr 2e-5), and models read from an SSD hold no eval rows out ([Poros on a Mac](https://github.com/Caistro-Labs/poros/blob/main/docs/mac.md)).

Run `poros` on its own for the guided session.

`poros machine` says whether this machine is ready to train. Chats train with SFT and preference pairs with DPO (IPO, KTO, ORPO and SimPO are built in), and `poros export` writes a merged model for vLLM. Guides: [Quickstart](https://github.com/Caistro-Labs/poros/blob/main/docs/quickstart.md) · [Installation](https://github.com/Caistro-Labs/poros/blob/main/docs/install.md).

## For coding agents

Claude Code, Codex and other agents drive Poros through `poros agents`: the same commands with one JSON object on stdout, a versioned schema, exit codes that say what happened, and no prompts. A question comes back as JSON with the command for each answer.

```
poros agents                                         # the guide: every command, its JSON, the rules
poros agents machine                                 # is this machine ready to train
poros agents train Qwen/Qwen2.5-0.5B-Instruct --data notes.jsonl   # returns a run id at once
poros agents run watch <id> --wait 30                # until it ends
poros agents export <id> --output ./adapter
```

The full contract: [AGENTS.md](https://github.com/Caistro-Labs/poros/blob/main/AGENTS.md).

<sub>Star the repo to keep it handy for your next run.</sub>

## Performance

<!-- fill:top -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-72b-4090-dark.webp">
  <img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-72b-4090-light.webp" width="100%" alt="Qwen2.5-72B in 13.5 GiB. LoRA on one 24 GB RTX 4090, 17.7 s a step of 8 rows of 512 tokens. Its 4-bit weights, 41.4 GiB, run far past the 24 GB card line; Poros reserves 13.5 GiB of VRAM.">
</picture>

<p align="center"><sub>Qwen2.5-72B on one RTX 4090: peak VRAM reserved, LoRA rank 16, the default <code>efficient</code> path. <a href="https://github.com/Caistro-Labs/poros/blob/main/docs/bench.md">Benchmarks</a></sub></p>
<!-- /fill:top -->

<!-- fill:performance -->

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-mac-16gb-dark.webp">
  <img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-mac-16gb-light.webp" width="720" alt="Five models on a 16 GB Mac: the peak memory of the built-in recipes on an M4 Mac with 16 GB. Qwen2.5-0.5B 2.3 GiB at 0.7 s per update, Qwen2.5-7B 4.4 GiB at 5.6 s, Qwen2.5-32B 7.2 GiB at 17.9 s, Qwen3-30B-A3B 9.1 GiB at 18.5 s, Qwen2.5-72B 11.4 GiB at 41.0 s. Rows of 128 tokens; 256 for the 0.5B and 7B.">
</picture>
</p>

<p align="center"><sub>Each recipe's certified run on an M4 Mac with 16 GB of unified memory.</sub></p>

- **Qwen3-30B-A3B** on an RTX 4090: 9.1 GiB VRAM reserved, 4.6 s a step.
- **Qwen3-30B-A3B** on an 8 GB RTX 4060 Laptop: 6.0 GiB VRAM reserved, 13.6 s a step (256-token rows, rank 8, experts on the SSD).
- **Inkling 2 Mini** on an RTX 4090: 16.3 GiB VRAM allocated, 12.0 s a step. On a 16 GB M4 Mac (checked): 10.4 GiB peak, 30.0 s a step of one 128-token row.
- **Qwen4-35B-A3B-FP8** on an RTX 4090: 5.63 s/update on 4 rows of 2,048 tokens (down from 9.96 s). Under a 12 GiB VRAM cap at 1,024 tokens, it trains 4 rows an update with no `--force` (4.78 s at 1x4, 2.82 s at 4x1), keeping all routed experts, attention, Gated DeltaNet, hyper-connections, and shared expert trainable while spilling expert optimizer state to pinned host RAM.
- **Muse Glimmer 1.5** (26.5B text) on an RTX 4090, 8 rows an update: 19.5 GiB by nvidia-smi and 4.01 s on chats up to 1,024 tokens (16.1 GiB RAM), or 19.4 GiB and 17.9 s at 2,048 tokens (20.8 GiB RAM). In 8 GB of VRAM, measured on an RTX 4090 limited to 8 GB, rows of about 1,000 tokens use 7.5 GiB on the card, take 12.7 s and need about 30 GiB of system RAM. On a 16 GB M4 Mac from an external SSD, one 256-token row takes 13.8 s at 9.7 GiB peak.

A step is 8 rows of 512 tokens at LoRA rank 16 unless noted. Every setting and run: [Benchmarks](https://github.com/Caistro-Labs/poros/blob/main/docs/bench.md).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-cli-run-dark.webp">
  <img src="https://raw.githubusercontent.com/Caistro-Labs/poros/main/docs/assets/readme-cli-run-light.webp" width="720" alt="poros runs on a finished run: Trained cert-big-72b, Qwen2.5-72B-Instruct on sample-chats.jsonl on an RTX 4090. A loss chart falling over 16 steps; final loss 5.4421, down 16 percent; held-out loss 6.4862 at the base and 5.4462 at step 16; 16 of 16 steps in 6m 05s; vram 11.9 GiB peak of 23.5 GiB; 205 tok/s, 20.02 s/step; ram 45.3 GiB peak.">
</picture>
</p>

<p align="center"><sub><code>poros runs</code> on a finished run: the built-in <code>big-72b</code> recipe's certified run on an RTX 4090.</sub></p>

## Media (speech, music, image, video)

`poros media` opens a picker, trains a LoRA adapter on your own recordings, images, or clips, and renders a sample with it.

- **Speech and audio:** Whisper, wav2vec 2.0, F5-TTS, VoxCPM2, Dia, MusicGen Small, and AudioLDM. On FLEURS Swahili, `whisper-small` drops held-out WER from 0.858 to 0.324 on a Colab L4 (and 0.883 to 0.566 in 9 minutes on a 16 GB M4 Mac). MusicGen Small runs at 2.30 s/update in fp32 vs. 4.38 s for `musicgen-dreamboothing` in fp16.
- **Image and video:** One Diffusers trainer covers SDXL, SD 3.5, FLUX.1, Chroma, PixArt-Sigma, Sana, Wan 2.1, LTX-Video, CogVideoX, HunyuanVideo, and Qwen-Image, plus recipes for SD 1.5, AnimateDiff, FLUX.2 Klein Base, Wan 2.2 TI2V, and LTX-2.
- **Bounded memory:** Before step 1, Poros probes one forward/backward pass and picks resident, checkpointed, streamed, or SSD placement (`--placement auto|resident|stream|ssd`), streaming oversized text encoders from disk so they do not set the peak. On a Colab L4, Wan 2.1 1.3B (49 frames, 480p) peaks at 6.17 GiB vs. 11.10 GiB for `finetrainers` (UMT5-XXL at 1.97 GiB), SDXL runs at 0.58 s/update and 9.93 GiB vs. 0.85 s and 11.65 GiB for the `diffusers` script, and full-weight LTX-2 trains from host RAM and renders video with sound.

```bash
poros media                           # interactive picker: train + render a sample
poros agents media models             # JSON list for coding agents
```

All media measurements, including what runs on a 16 GB Mac: [Media benchmarks](https://github.com/Caistro-Labs/poros/blob/main/benchmarks/media.md) · [Media guide](https://github.com/Caistro-Labs/poros/blob/main/docs/media.md).

<!-- /fill:performance -->

The raw benchmark logs live in a companion repository, [Caistro-Labs/poros-benchmarks](https://github.com/Caistro-Labs/poros-benchmarks), at the same `docs/validation/` paths the docs and the paper cite.

## How it works

1. **System RAM.** The frozen base waits in host memory as NF4, or on an SSD with `--store ssd`, and on a Mac.
2. **One block at a time.** Each block of layers streams onto the GPU beside the adapters, runs, and is dropped. The backward pass streams the blocks again in reverse and recomputes them.
3. **The adapters.** The base stays frozen, so the adapters are all that learns. Export them, or a merged model.

On a dense model that fits in VRAM, the adapter Poros trains matches a standard resident run under `torch.equal`, and `poros prove` checks it on your machine. More in [Streaming and memory](https://github.com/Caistro-Labs/poros/blob/main/docs/streaming.md).

- Dense models now support `--store ssd` on NVIDIA GPUs (4 GiB default RAM read ring, the same adapter as `--store ram`).
- Custom Triton kernels and CUDA graphs cut launch and dequant overhead: in-register FP8/NF4/NVFP4/MXFP8 MoE GEMMs, whole-layer and Gated DeltaNet CUDA graphs, deterministic FP32-accurate Triton GQA, single-GEMM chunked LM head, and zero-VRAM `mmap` Engram lookups.

## Python

`poros.Run` gives you a plain training loop, one step at a time:

```python
import poros

run = poros.Run.create("Qwen/Qwen2.5-7B-Instruct", rank=16,
                       length=512, dataset="chats.jsonl")
data = poros.data.chats("chats.jsonl", run.tokenizer, length=512)
for step in run.steps(200):
    run.forward_backward(data.batch(step))
    run.optim_step()
run.save()   # prints where: ./poros_output/checkpoint-199
```

See [Training](https://github.com/Caistro-Labs/poros/blob/main/docs/training.md) for the objectives, data shapes and checkpoints.

## Supported models and limits

- **Dense:** Qwen2.5, Qwen3, Qwen3.5 / 3.6 / 3.8, Gemma 3, Gemma 4 (not E2B or E4B), Muse Glimmer 1.5.
- **MoE:** Qwen3 MoE, Qwen3.5 / 3.6 MoE, Gemma 4 MoE, OLMoE, Qwen2 MoE, DeepSeek-V2, Inkling 2, Qwen4 MoE (validated on Linux with an NVIDIA GPU; on a Mac, checked at 128-token rows).

Any model of a listed architecture trains at any size; `poros check <model>` reads its `config.json` before you download. See [Architectures](https://github.com/Caistro-Labs/poros/blob/main/docs/architectures.md) and [Models](https://github.com/Caistro-Labs/poros/blob/main/docs/models.md).

- **One GPU, LoRA.** Multi-GPU and full fine-tuning are not supported yet.
- **Streaming costs time.** A model that fits comfortably on your card trains faster without it.
- **RAM and disk.** Dense models live in system RAM; building the [SSD expert store](https://github.com/Caistro-Labs/poros/blob/main/docs/streaming.md#the-ssd-expert-store) needs room for the full download too.
- **Platforms.** Windows is not supported and WSL2 is untested. The full list: [Limits](https://github.com/Caistro-Labs/poros/blob/main/docs/limitations.md).

The [docs](https://github.com/Caistro-Labs/poros/blob/main/docs/index.md) are also at [caistrolabs.com/docs](https://caistrolabs.com/docs/), and `poros docs` serves them offline. Coding agents read [AGENTS.md](https://github.com/Caistro-Labs/poros/blob/main/AGENTS.md) and `poros agents`. To cite Poros, use [CITATION.cff](https://github.com/Caistro-Labs/poros/blob/main/CITATION.cff).

## License

Poros is [Apache-2.0](https://github.com/Caistro-Labs/poros/blob/main/LICENSE), built by [Caistro Labs](https://caistrolabs.com). Report a bug in [issues](https://github.com/Caistro-Labs/poros/issues) or share an idea in [Discussions](https://github.com/Caistro-Labs/poros/discussions); [CONTRIBUTING.md](https://github.com/Caistro-Labs/poros/blob/main/CONTRIBUTING.md) explains how.

Qwen2.5-72B and its Instruct model use the Qwen license; Poros itself is Apache-2.0.
