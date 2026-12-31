# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.8] - 2026-12-31

For any run, this release fixes `--overwrite` on bad data, saves the finished run before its last score, and adds a card-memory note. It also fixes ShareGPT chats and adds warnings and refusals for `.parquet` files, folders and Hub datasets. What a run learns from a single `.jsonl`, `.json` or `.csv` training file is the same as before.

### Fixed
- ShareGPT chats (rows with `conversations`, `from` and `value`) from a `.parquet` file, a folder or a Hub dataset did not train properly in 1.0.7. On some models, including all Qwen2.5 models we tried, Poros trained only the model's default system prompt and none of your text, with no warning. Their `human` and `gpt` turns now train with `user` and `assistant` roles; if you trained on such data in 1.0.7, start that run again instead of resuming it.
- A held-out `--eval` file with ShareGPT chats, given beside a `.parquet` file, a folder or a Hub dataset, is now read with the same `user` and `assistant` roles.
- In 1.0.7, `--overwrite` deleted the earlier run before reading the new data, so a bad row or an unreadable file could leave that run gone. `--overwrite` now clears the earlier run only after the new data has been read in full, leaving that run in place if the new data cannot train.
- Scoring held-out rows or a held-out file after the last step could run out of memory and lose the training since the last checkpoint. Poros now saves the finished run before the last held-out score, for chats, preference pairs, `.parquet` files, folders and Hub datasets. If the last score fails, the error says where the adapter is.
- One training row with a very long answer could run a card out of memory. This showed up on Qwen4-35B-A3B on a 24 GB card with 2 rows a batch. Poros now needs less memory for long answers and trains the same adapter.

### Changed
- Preference pairs (rows with `chosen` and `rejected`) from a `.parquet` file, a folder or a Hub dataset trained as plain text in 1.0.7. They are now refused with a message that says why. Preference pairs train from a `.jsonl` file with `prompt`, `chosen` and `rejected`.
- A chat with a turn that the model's chat template would leave out now stops the run and names the row, instead of training without that turn. Poros checks the first 100 rows of a `.parquet` file, a folder or a Hub dataset.
- Chats from a `.parquet` file, a folder or a Hub dataset still train on every token, the questions too. The run now says so before it starts. It also prints the command to save the rows as a `.jsonl` file, which trains on the answers only.
- In the models browser (`/models`), Muse Glimmer 1.5 now has its own Meta section with Meta's logo. That section showed the account name `meta-models` and no logo in 1.0.7.
- Poros now prints a note before a run that comes close to the card's memory. That note appears only when Poros has not measured the run's full peak on that card. Nothing is refused because of it.

## [1.0.7] - 2026-12-29

Poros 1.0.7 adds LoRA training for Muse Glimmer 1.5 (a dense 26.5B text model) on an NVIDIA GPU and on a 16 GB Apple silicon Mac. It also adds command-line `.parquet` training, lowers loading and output-head memory, and fixes bugs in merged exports, target checks, Python sessions, sequential runs and Mac runs.

### Added
- Train Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`) with LoRA on an NVIDIA GPU by its Hub name, with no extra flag; its vision part is kept untouched. Poros uses free card memory for speed and takes less when the card is smaller.
- Train Muse Glimmer 1.5 in 8 GB of VRAM, measured on an RTX 4090 limited to 8 GB, with about 30 GiB of system RAM. Poros moves the word tables to system RAM by itself and trains the same adapter byte for byte as on the full card.
- Train Muse Glimmer 1.5 on a 16 GB Apple silicon Mac by its Hub name with no extra flag, for both SFT chats and DPO pairs. Poros reads the model from an SSD by itself, and resuming a killed run matches an uninterrupted run.
- Train Muse Glimmer 1.5 on rows past 2,048 tokens with Poros's own attention kernel.
- When system RAM is short for Muse Glimmer 1.5, Poros switches to `sequential` and reports the speed cost, or stops before loading and reports the RAM needed, free RAM and a shorter `--seq-len`.
- Keep Muse Glimmer 1.5 prompts consistent across days. Poros fixes the date its chat template writes into prompts at the start of a run for resume and eval, and `template_date` sets another date.
- Train directly from `.parquet` files on the command line.

Muse Glimmer 1.5 measurements (LoRA rank 16; card figures from `nvidia-smi`, Mac figures are peak unified memory):

| Machine | Rows | Seconds an update | Card or Mac peak | System RAM |
| --- | --- | --- | --- | --- |
| RTX 4090 (24 GB) | 8 chats, up to 1,024 tokens (about 400 avg) | 4.01 | 19.5 GiB | 16.1 GiB |
| RTX 4090 (24 GB) | 8 rows of 2,048 tokens | 17.9 | 19.4 GiB | 20.8 GiB |
| RTX 4090 limited to 8 GB | 8 rows, about 1,000 tokens | 12.7 | 7.5 GiB | about 30 GiB |
| RTX 4090 (24 GB) | 4 rows of 4,096 tokens | 19.9 | 19.8 GiB | 28.2 GiB |
| 16 GB M4 Mac (SSD) | 1 row of 256 tokens | 13.8 | 9.7 GiB | unified |
| 16 GB M4 Mac (SSD) | 1 row of 1,024 tokens | 50.6 | 8.9 GiB | unified |

### Changed
- The word tables are read from disk as needed while loading, and Muse Glimmer 1.5's vision part is not read at all, so loading needs less system RAM.
- Muse Glimmer 1.5 defaults to one layer a block at every length.
- Dense models with a chunked output head use a little less memory, with the same adapter and speed.
- `.txt` files are read as one row per line in both `poros data` and `poros train`.
- Quoted module lists such as `'["q_proj","v_proj"]'` are read as module names.
- `Run.create` names the setting you meant on unrecognized arguments, such as `"Use rank="` or `"Did you mean warmup_steps=?"`.

### Fixed
- After a short run or one at a low learning rate, such as preference training or the Mac recipes, `poros export --format merged` in 1.0.6 and earlier silently rounded away part or most of the adapter's change (held-out loss 0.659 against 0.516 on Muse Glimmer 1.5). The export now keeps it, and `--json` reports how much was kept. If you merged such an adapter, export it again.
- On Qwen3 (the models that can think, such as Qwen3-8B; not the 2507 Instruct or Coder ones), Qwen3.5 and Qwen3.6-35B-A3B, chats with several answers trained only the last answer in 1.0.6 and earlier, although `train_on: answers` (the default) means all of them. Tool-call chats could lose answers the same way, and chats that end on a user's message were left out. These answers are now trained, except an earlier answer on Qwen3 that begins with a blank line. Runs on such chats train differently from before: train them again to get the full effect. If an unfinished run from an earlier version is refused on resume because its rows differ, start it again.
- Targeting `embed_tokens` or `lm_head` beside other LoRA targets left them at their starting values without warning. New runs with those targets are now refused before `--overwrite` deletes an earlier run, while earlier runs still resume, score, export and start new ones with `--from`.
- Chats with a `tool_calls` field trained without the calls and without warning in 1.0.6 and earlier. `poros data` and `poros train` now refuse such rows and name the first one; a call written into a message's `content` trains.
- Training into a folder keeps a `README.md` you wrote yourself, and `--overwrite` removes only the adapter, `checkpoint-<number>` folders and run files by the names Poros gives them. A merged export is refused in a folder that holds `adapter_config.json`.
- Running two trainings in one Python process with different `precision` or `linear_attention` settings trained the second run with the earlier run's setting on dense Qwen3.5, 3.6 and 3.8 models. Each run now uses its own settings.
- On dense Qwen3.5-family models, `path: sequential` differed by rounding from the default path on rows of 256 tokens and shorter. It now matches the default path's adapter, so sequential runs change bits on those rows.
- Closing a trainer in Python kept its CUDA graph memory allocated. Closing a trainer now frees that memory.
- Passing a short name matching one model, such as `poros train glimmer --data x` or `inkling`, opened a start card that did nothing on Enter. It now selects that model directly.
- `poros init` wrote a short model ID that `poros train` then rejected. It now writes the model's full ID.
- Mac: `poros.Run.open` refused every saved run. Saved runs now open normally.
- Mac: `poros train` asked for room to download a model again when its finished 4-bit copy was already on disk. It now uses the existing copy.
- Mac: `poros.Run` showed `"peak 0.0 GiB"`. It now shows the measured peak.
- Mac: the memory guard did not start until after initial held-out scoring. It now covers scoring and reference passes from the start to the last update, stopping cleanly mid-pass while keeping finished updates.
- Mac: since 1.0.5, runs made through `poros.Run` or a recipe had a rounding difference from the certified adapter (not a quality difference). They match the certified adapter again, so runs trained that way on 1.0.5 or 1.0.6 will not repeat exactly.

## [1.0.6] - 2026-12-17

Poros 1.0.6 adds LoRA training and rendering for speech, music, images and video. Python, the
terminal picker and agent commands use the same media trainers. For LLMs, Qwen4-35B-A3B trains
faster at 2,048 tokens and fits a 12 GiB GPU cap, and a set of check and message bugs is fixed.

### Added
- Train a LoRA adapter on your own recordings, images or clips, then render a held-out prompt
  with it in a new process. See [Media training](docs/media.md).
- One trainer covers eleven Diffusers image and video models: SDXL, Stable Diffusion 3.5, FLUX.1,
  Chroma, PixArt-Sigma, Sana, Wan 2.1, LTX-Video, CogVideoX, HunyuanVideo and Qwen-Image. It reads
  the pipeline type from the checkpoint. Each model trained ten steps on a Colab L4, reloaded in a
  new process and rendered a held-out prompt. On a Colab T4, SDXL, Sana, Stable Diffusion 1.5
  and MusicGen Small passed the same test, and Whisper small trained there at its defaults. The results for every model are in [the media
  measurements](benchmarks/media.md).
- Built-in recipes train F5-TTS, VoxCPM2 and Dia for speech, MusicGen Small for music, AudioLDM for
  sound, and Stable Diffusion 1.5, AnimateDiff, FLUX.2 Klein Base, Wan 2.2 TI2V and LTX-2 for
  images and video.
  LTX-2 trained on its full weights on a Colab L4, streamed from host RAM, and rendered video with
  sound.
- Whisper and wav2vec 2.0 train for speech recognition. A run reports the held-out word error rate
  before and after training. `poros media transcribe` scores a manifest with and without the
  adapter.
- New `poros media` command. Alone, in a terminal, it asks for the kind of model, the model and
  the data, trains, then renders a sample. Its subcommands are `train`, `sample`, `transcribe`,
  `repair`, `lab` and `models`.
- `poros agents` covers media too. `poros agents media models` lists the models, and each
  `poros agents media` command prints one JSON result. `poros agents schema media` gives its
  schema.
- `poros.media` in Python: `models`, `train`, `sample`, `transcribe` and `repair`. A port of
  another architecture can publish its trainer to the same picker.
- Controls for the image and video trainer: `--placement auto|resident|stream|ssd`,
  `--keep-blocks` (blocks that stay on the GPU while the rest stream), `--prefetch` (blocks read
  ahead while one computes), `--vram-budget` (the GiB a run may use, to share a card) and
  `--check` (print the memory plan and train nothing).
- `--placement ssd` keeps the denoiser's blocks in a file on an SSD, built once from the
  checkpoint, so a denoiser larger than host RAM trains.
- `--runs` trains several adapters on one copy of the base. Each run has its own data, output,
  seed, learning rate, rank and held-out data, and its own `receipt.json`.
- A resident run with one adapter replays each step as a CUDA graph (`cuda_graphs`, on by
  default).
- Cards without bf16 (compute capability 7.5, such as a T4 or an RTX 20 series) train SDXL, Sana,
  Stable Diffusion 1.5, MusicGen Small and Whisper. Image models run an fp16 base there, with
  each run's loss scaled.
- `checkpoint_every` saves a resume point every N steps for the image and video trainer,
  MusicGen, AudioLDM, Stable Diffusion 1.5, AnimateDiff, F5-TTS, Whisper, wav2vec 2.0 and Dia.
  Running the same command again continues from it.
- `poros bench compare --wall-time` compares the time from launch to exit. Benchmark records now
  keep that time and a hash of the shared training settings.

### Placement
- Before step 1, the image and video trainer plans its memory. A probe runs one forward and
  backward pass and measures each block's weights and saved activations. The plan then picks the
  fastest placement that fits the card, less a headroom of 1 GiB or 8% of the card: resident,
  checkpointed (resident with activations recomputed), or streamed with as many blocks kept on the
  GPU as fit. `receipt.json` records the plan and the measured peaks.
- Before any weights download, the plan checks host RAM. If the denoiser does not fit beside the
  trainer, its blocks go to an SSD store, or the run is refused with the RAM it needs.
- Encoding runs one encoder at a time, before the denoiser loads. A text encoder too large for
  its room streams to the GPU a layer at a time from its files. So a large text encoder, such as
  UMT5-XXL for Wan, does not set the run's peak.
- A run asked to stream, on a card that holds the whole model and its activations, runs resident.
  Streaming would only add recompute there.
- The other media trainers default to `execution: auto`. The model stays on the GPU when its weights
  leave a quarter of the card free. Otherwise its frozen blocks stream from host RAM.
- If the first update runs out of memory, the image, video, music and sound trainers retry with
  gradient checkpointing, then with streaming.
- VoxCPM2 streams by default. Whisper, wav2vec 2.0 and Dia stay on the GPU. If Whisper or
  wav2vec 2.0 runs out of memory, the update is split into smaller micro-batches with the same
  total, so each update still averages `batch_size` rows.
- Placement, kept blocks, read-ahead, the SSD store, CUDA graphs and `--runs` give the same
  adapter byte for byte with deterministic attention (PyTorch's math kernel, as the GPU test runs
  them). The default fused attention is not deterministic, so two runs with the same settings
  differ in the last digits. fp16 SDXL on a T4 is not reproducible run to run either.

### Measured
All on one NVIDIA L4 (24 GB) on Colab, December 16 to 18. GiB here is bytes divided by 1024³.

- SDXL: 0.58 s an update, against 0.85 s for the diffusers script
  `train_text_to_image_lora_sdxl.py`. Both ran 1,000 updates at batch 1, rank 16 and learning rate
  1e-4, in bf16, on the same 400 captioned images at 768 pixels. Peak GPU memory by nvidia-smi was
  9.93 GiB against 11.65 GiB, 1.73 GiB less. On 20 held-out prompts at two seeds, quality was close
  on CLIP: 0.226 against 0.235 for matching the prompt, and 0.777 against 0.762 for matching the
  held-out image.
- MusicGen Small: 2.30 s an update in fp32, against 4.38 s for musicgen-dreamboothing in fp16 with
  gradient checkpointing. Both used its documented settings (16 rows an update, rank 16, learning
  rate 2e-4) on the same 24 excerpts of up to eight seconds. The whole run took 48 s against 98 s.
- Wan 2.1 1.3B: higher CLIP scores than finetrainers on both measures. Both ran 500 updates at rank
  32 and learning rate 5e-5 on finetrainers' own 40-clip example, at 49 frames and 480 pixels. On 7
  held-out prompts at two seeds, prompt match was 0.361 against 0.322 (base 0.300). Match to the
  held-out clip was 0.844 against 0.774 (base 0.743).
- Wan 2.1 1.3B memory, at the same settings: the plan picked checkpointed, with all 30 blocks
  kept. The training loop peaked at 5.50 GiB allocated, against 10.805 GiB for finetrainers, also
  checkpointed. Encoding peaked at 1.97 GiB, with the UMT5 text encoder streamed from its files.
  The whole run peaked at 6.17 GiB by nvidia-smi, against 11.10 GiB for finetrainers. Host RAM
  peaked at 37.0 GB.
- Whisper on FLEURS Swahili (rank 32, 200 test clips): word error rate went from 0.858 to 0.324
  for whisper-small after 300 updates of 16 clips. Whisper trains on recordings of 30 s or less,
  so 29 of the first 1,000 training clips were left out. For whisper-large-v3-turbo it went from
  0.324 to 0.215 after 400 updates of 8 clips.

### On a Mac
- Media training runs on the GPU of an Apple silicon Mac, with the same commands and settings.
  On an M4 with 16 GB, Whisper, wav2vec 2.0, MusicGen Small, AudioLDM, Stable Diffusion 1.5,
  SDXL, Sana and AnimateDiff trained, and the image, video and sound models rendered. Dia trained
  but swapped. Speeds and memory are in [the media
  measurements](benchmarks/media.md#on-a-mac).
- On that Mac, SDXL at its default 1024 pixels trains with every block recomputed, about 9.4 s a
  step, because holding it resident would swap. At 512 it stays resident, at 1.5 s a step.
  `execution: resident` keeps every block resident.
- On that Mac, Whisper small went from 0.883 to 0.566 word error rate on 40 held-out FLEURS
  Swahili clips after 9 minutes of training.
- A Diffusers image or video model too large for the Mac is refused before it downloads. On 16
  GB this covers models with a T5-XXL or larger text encoder, and FLUX.1, Chroma, Qwen-Image and
  HunyuanVideo.
- FLUX.2 Klein Base, Wan 2.2 TI2V, LTX-2 and VoxCPM2 refuse a Mac's GPU by name. With `device`
  set to `cpu` they run on its CPU.
- When a Mac runs out of memory, the error names a fix, and the image, video, music and sound
  trainers retry with gradient checkpointing, as on NVIDIA.

### LLM training
- Qwen4-35B-A3B-FP8 with rows up to 2,048 tokens (1 row x 4 micro-batches) now takes the
  efficient path when `path` is unset. On an RTX 4090 an update takes 5.63 s, down from 9.96 s
  on the sequential path, and trains the same adapter. Median of updates 6 to 30, rank 16.
- A MoE run keeps its expert optimizer state on the GPU when it fits. When it does not, the state
  starts in page-locked host RAM instead (5.16 GiB for Qwen4-35B-A3B at rank 16).
  `POROS_OPTIMIZER_STATE=device` keeps it on the GPU.
- The check reads a per-process GPU memory cap as the memory a run may hold. With the RTX 4090
  capped at 12 GiB this way, Qwen4-35B-A3B-FP8 trains at its defaults with no `--force`: 4.78 s
  an update at 1 row x 4 and 2.82 s at 4 rows x 1 (rows up to 1,024 tokens), against 4.04 s and
  1.94 s with no cap, to the same adapters. At 8 GiB the check says the run will not fit.
- A Hub id names itself, and a size such as `8b` names only that size. `Qwen/Qwen3-8B` and
  `qwen3-8b` used to resolve to Qwen4-35B-A3B-FP8.
- `poros agents train --check` says host RAM when host RAM refused a run. A run past the card
  is offered `path=sequential`, a smaller `--block-size` or a shorter `--seq-len` before
  `--force`, where the check passes them.
- A run whose host RAM peak leaves under 1 GiB free warns at `--check` and at the start, and
  names `--store ssd`.
- A certified card whose memory is within 1% of the certified one stays certified.
- The out-of-memory hint reads the configured length and never offers a longer one.
- `poros eval` short of host RAM says how much it needs, from the run's own peak, and the
  command to run again.
- The merge command a config eval prints uses `--format merged`. `poros agents update --check`
  works. A Poros newer than PyPI's latest is not downgraded.
- `poros machine` wraps a long reason, and offers no `train` when the machine cannot train.
- A resumed run's run card counts its steps from where it resumed.
- In agent mode, messages name agent commands. A stopped foreground run names its checkpoint by
  its step.

### Not supported
- The image and video trainer does not run Lumina 2, HiDream, CogView4, Mochi, Stable Audio or
  AudioLDM 2 yet.
- Speech models other than Whisper, wav2vec 2.0, Dia, F5-TTS and VoxCPM2 are not supported. CSM is
  gated on the Hub. XTTS and CosyVoice are not Transformers models. Orpheus needs codec-token data,
  which Poros does not prepare.
- FLUX.2 Klein Base, Wan 2.2 TI2V, LTX-2 and VoxCPM2 have no mid-run resume.
- On a Mac's GPU, FLUX.2 Klein Base, Wan 2.2 TI2V, LTX-2 and VoxCPM2 do not train, nor do
  Diffusers models too large for the Mac. On NVIDIA, media models other than the five above need
  compute capability 8.0 or newer. Older cards are refused before anything downloads.
- `--keep-blocks`, `--prefetch`, `--vram-budget`, `--runs` and `--check` apply to the image and
  video trainer only.
- Singing with lyrics and full-song composition are not supported.

### Supported releases
- Install with `pip install poros-train`. The first `poros media` run asks one question, with the
  sizes, then installs the media packages it needs, makes VoxCPM2's own environment and
  downloads the model's weights before it starts. `--check` downloads no model weights: before
  the download it says how much a run would fetch.
- Video runs without a system FFmpeg. Poros uses the FFmpeg on PATH, else the build the media
  packages install (imageio-ffmpeg).
- Images train and render at the checkpoint's own size by default: 1024 for SDXL, PixArt-Sigma,
  Stable Diffusion 3.5 and Sana 1600M, else 512.
- Checkpoints that ship only fp16 weights, such as RunDiffusion/Juggernaut-XL-v9, load in that
  variant.
- LTX-2 downloads only the files its pipeline loads: 92.1 GB.
- The media extra pins Diffusers 0.38.0. The L4 runs above used PyTorch 2.14.1 with CUDA 13.0.
- F5-TTS and MusicGen Small weights are CC BY-NC 4.0, for noncommercial use.

## [1.0.5] - 2026-12-16

Poros 1.0.5 adds SSD layer storage for dense models on NVIDIA GPUs, an opt-in `fast` precision
mode, and broader default LoRA adapters on MoE models. It also speeds up dense and MoE training,
lowers Mac peak memory, and fixes check, resume, eval, and CLI bugs.

### Added
- Dense models larger than host RAM can now train on NVIDIA GPUs with `--store ssd`
  (`store: ssd` in a config). Frozen 4-bit layers live in a `.sss` file on the SSD instead of host
  RAM. Training reads each block ahead of the GPU into a 4 GiB host RAM buffer (`sss_ram`). The
  first run writes the `.sss` file at 0.52 GB per billion weights, and later runs of the same
  model reuse it. Training gives the same adapter as `--store ram`. On a Mac nothing changes:
  `store=ssd` already reads dense layers from the drive.
- `train --check` now shows the SSD store's host RAM and disk use (`plan.store`). When host RAM is
  too small for a dense run, the refusal suggests `--store ssd` if the check passes it.
- A new `precision` setting lets you opt in to `fast` mode (`full` is the default). On dense
  Qwen3.5, 3.6, and 3.8 models, `fast` speeds up linear attention and full attention with 16-bit
  multiplies and fp32 sums. Errors are near 1e-3 instead of near 1e-6. On MoE models, `fast` saves
  memory by keeping the expert optimizer's moments in 8 bits. It is not faster. Both `full` and
  `fast` stay deterministic, and a Mac refuses `fast`. A resume keeps the precision its checkpoint
  ran with, and warns if the setting differs. The run's record says which precision ran. See
  [Precision](docs/training.md#precision).

### Changed
- MoE models on NVIDIA GPUs now train more than their experts by default, as Unsloth does. LoRA
  also trains attention, linear attention (Gated DeltaNet), Qwen4's hyper-connections, the shared
  expert, and any dense MLP layer. Routers stay frozen. On Qwen4-35B-A3B at rank 16 that is 976.0M
  trainable parameters, up from 922.7M. Inkling 2 Mini keeps its own layers, and on a Mac a MoE
  model still trains its experts alone.
- `lora_target_modules` now works on MoE models, and the memory check counts the added adapters.
  Set `experts` to train the experts alone, as before 1.0.5, or pass a list of names to train the
  experts plus those layers. `lm_head` and `embed_tokens` are refused.
- The added MoE adapters stay fast. On Qwen4-35B-A3B-FP8 on an RTX 4090 (rank 16, rows up to 1,024
  tokens, 1 row x 4 micro-batches), an update takes 3.94 s. The experts alone take 2.95 s. Over 30
  updates, they lower held-out loss from 1.4679 to 1.0896, versus 1.0681 with the added adapters.
  Their weights stay fp32, while their math runs fused with each frozen layer in the model's dtype.
  The optimizer steps them in batches.
- Dense Qwen3.5, 3.6, and 3.8 models on NVIDIA GPUs now use Poros's linear-attention kernel by
  default. Set `linear_attention: reference` to keep the standard implementation. Checkpoints from
  1.0.3.1 or earlier resume on the standard implementation they trained with.
- Dense Qwen3.5-family runs with rows up to 2,048 tokens now default to `block_size` 1 when unset
  (other models stay at 4). That makes them faster because each layer replays from CUDA graphs.
- Dense runs make fewer copies and update faster by keeping streamed blocks on the GPU after
  update 1, wherever they fit beside the longest row.
- MoE runs fit more experts in GPU memory. When `path` is unset, the expert cache grows into the
  GPU memory left free after update 1. MoE SFT runs also size the expert cache for the longest row
  in the data instead of `max_seq_length`.
- Inkling 2 Mini frees GPU memory for more experts by keeping its frozen embedding table in host
  RAM. When the expert cache cannot hold every expert, the expert optimizer's state moves to
  pinned host RAM too. Values stay the same.
- Inkling 2 Mini needs much less host RAM. The loader now maps the checkpoint file a piece at a
  time as it reads, and the expert optimizer's state is pinned without rounding each tensor
  up. On an RTX 4090 at rank 16, peak host RAM drops from 38.2 GiB to 22.7 GiB at the same speed
  and with the same adapter.
- A run now reports when the environment sets the CUDA allocator without expandable segments.
- On a Mac, peak memory drops by about 1 GiB at the same speed (2.22 GiB against 3.22 GiB on
  Qwen2.5-0.5B). Results differ from 1.0.3.1 only in the last decimals, within normal
  floating-point precision. For example, the step-1 loss is 1.8930020 against 1.8930026.

### Speed
All on an RTX 4090, rank 16, 30 updates, median of updates 6 to 30.

- Qwen3.8-27B (dense, default settings): 2.18 s an update at 1 row x 4 micro-batches of up to 1,024
  tokens, 2.24 s at 4 rows x 1, and 9.58 s at 1 row x 4 of 2,048 tokens.
- Qwen4-35B-A3B-FP8 (default adapters, rows up to 1,024 tokens): 3.94 s an update at 1 row x 4,
  1.96 s at 4 rows x 1, and 2.95 s at 1 row x 4 with the experts alone.
- Inkling 2 Mini (against 1.0.3.1): 5.12 s an update at 1 row x 4 of up to 1,024 tokens, down from
  8.32 s. At 4 rows x 1 it takes 2.30 s, down from 2.91 s. At 1 row x 4 of 2,048 tokens it takes
  8.15 s, down from 10.44 s.

### Fixed
- Qwen4-35B-A3B with the default adapters now fits at 2,048 tokens on an RTX 4090 instead of
  running out of memory. `poros.Run`'s full head now takes its log-softmax a chunk at a time.
- MoE out-of-memory errors now suggest `path=sequential` or a shorter `--seq-len` instead of
  `block_size`, which MoE runs refuse. Out-of-memory hints on a resume suggest only settings a
  resume accepts, not new adapter targets.
- Every way of restarting a MoE run saved before 1.0.5 (resume, reload, eval) now treats it as an
  experts-only run, matching how it trained. This includes Gemma 4 runs and old runs that left
  only checkpoints.
- MoE runs now refuse an unknown name in `lora_target_modules` before the model loads.
- On a Mac, `lora_target_modules: ["experts"]` now runs the same as `experts`.
- The linear-attention kernel now hands very large calls (more than 65,535 rows x heads) to the
  standard implementation.
- `train --check` now refuses what starting the run would refuse, such as a setting a Mac rejects.
- The run plan omits memory and step-time figures it cannot size, such as a MoE run's adapters or
  `store: ssd` when `config.json` is missing.
- The dense SSD store now counts its quantization states in the disk check and leaves no `.qs.tmp`
  file after a failed write.
- `poros eval` on a DPO run started with `--from` now scores against the `--from` run's adapter,
  matching the reference it trained against rather than the bare base model.
- Watching a run with `poros runs <run> --follow` now counts every token a step ran (prompts and
  answers) so its tokens per second match the run's record. It used to count only answers, so a
  Mac run showed 79.9 tok/s where the run recorded 153.
- `poros recipes save` now keeps a run's `lora_target_modules` and `precision`.
- `poros agents` now always prints JSON, at a terminal too. `-f table` still prints a table.
- `poros update` now upgrades with `uv pip` when Poros is installed by uv into a venv with no pip.
- ShareGPT data whose `role` field says `human` or `gpt` is now read as user and assistant turns.
- `--overwrite` now clears the replaced run's cached DPO reference. A new DPO run in the same
  folder trains and scores against its own reference, not the old run's.
- With `--store ssd` and `--overwrite`, the disk check now runs before the old run is cleared.
- The SSD store's disk estimate for dense Qwen3.5-family models now counts their linear-attention
  layers, so the check catches a short disk before the download.
- `poros agents arch` now counts the adapters a MoE run trains by default, and reports
  Qwen4-35B-A3B-FP8 and Inkling 2 Mini's own releases as usable.
- `poros agents train run.yaml --check` now names the command that checks that config's model and
  data.
- A check's suggested next command now names the run that `--from last` meant, so it still points
  at it after a new run starts.
- On a Mac, an Instruct model now plans from its base model's measurement.

## [1.0.3.1] - 2026-12-09

Poros 1.0.3.1 fixes command handling in the Omarchy panel, missing card marks in inline sessions,
and the pull-request base branch note.

### Fixed
- Omarchy panel: Start now runs `poros agents train` directly with model, data file, and steps as
  separate arguments instead of passing a check-answer string to `sh -c`, adding nothing beyond
  Poros's confirmation flags (such as `--download` or `--force`); any other answer is not
  started, and the panel tells you to run it in a terminal.
- In inline interactive sessions (without full-screen tabs), opening a second card blanked the
  Caistro arch on earlier cards when kitty replaced the shared image. Each card title now keeps
  its own arch, while a live card redrawn in place still reuses its own.
- `CONTRIBUTING.md` now notes that pull requests should target `main`.

## [1.0.3] - 2026-12-09

Poros 1.0.3 shrinks the agent guide, connects exports to serving tools and `poros chat`, polishes
CLI refusals and progress output, and adds Colab notebooks and Omarchy desktop integration.

### Added
- `poros agents train --check`: returns fit verdict, download size, and start questions without
  starting a run (`poros.train_check.v1`).
- `poros agents skill install`: writes `SKILL.md` to `~/.claude/skills/poros` and
  `~/.agents/skills/poros` (`poros agents skill install --overwrite` replaces an edited copy,
  leaving `--force` for starting a run the memory check refused). The repo also ships the skill for
  the Claude Code plugin marketplace and `npx skills add`; when needed, the skill asks before
  installing Poros (`uv tool install --python 3.12 poros-train`) or upgrading an older install when
  `train --check` is refused (`uv tool upgrade poros-train` or `pip install -U poros-train`).
- `poros chat <run>` and `poros agents chat` (`poros.chat.v1`): talk to a trained run, with
  `--prompt` for one answer and `--compare` to show the base model's answer beside it.
- Serving commands printed after every export: vLLM (adding `--max-lora-rank` when rank exceeds 16)
  and GGUF conversion for Ollama and `llama.cpp`, plus the "Serve it" guide (`poros docs serve`).
- Periodic progress lines every 30 s during downloads, model loads, and long steps in piped and
  notebook output.
- Two Colab notebooks: Qwen4-35B-A3B on an L4 and Inkling 2 Mini on an A100.
- Interactive `poros` session keybindings card (`/keybindings`, `/keys`, or `?` on an empty
  prompt) listing every key grouped by where it works, context key hints on the right of the
  statusline (hidden under 60 columns), and new shortcuts `ctrl+pgup`/`pgdn` (previous/next tab)
  and `home`/`end` on an empty prompt (tab top/bottom).
- Omarchy (3 and 4) integration: `poros omarchy install` writes a launcher entry, plus on Omarchy 4
  (tested on 4.0.6; checked against 4.5 and 4.6) a theme-colored bar widget and panel (printing
  `omarchy plugin enable caistro.poros --section right`), or on Omarchy 3 a Waybar module. The bar
  shows the Poros mark and any live run's step, loss, and time left (including runs started by
  coding agents with `poros agents train`); clicking opens a panel to watch or stop the live run
  (loss curve, peak VRAM, Open in terminal), start a new background run (with fit and download
  checks), or open recent runs. Desktop notifications fire on run end, the CLI uses the active
  Omarchy theme's colors, and `poros machine` names Omarchy in its host line. Inert elsewhere.
  Added "Poros on Omarchy" docs.
- Update check and `poros update` (`/update` in a session; `poros agents update`): checks PyPI at
  most once a day in the background and prints one notice line when a newer release is out (never
  in JSON, pipes, agent runs, CI, or with `POROS_NO_UPDATE_CHECK=1` or `HF_HUB_OFFLINE=1`).
  `poros update` asks to confirm (unless `--yes`), upgrades via `uv`, `pipx`, or `pip` matching
  the install, and refuses while a run is active (`--check` prints versions and the command
  without upgrading); `poros agents version` adds `latest` and `update_available`.
### Changed
- Replaced the `▛▜` text glyph with the Caistro Labs arch, drawn in whole pixels as a two-cell
  image in terminals that support images (Ghostty, kitty, WezTerm, iTerm2) on Linux and macOS;
  terminals without image support (Apple Terminal, Alacritty, tmux), pipes, and agent output omit
  the mark. The Omarchy 4 bar and panel draw the same arch in the theme's color, and Omarchy 3
  Waybar text drops the glyph.
- Trimmed the `poros agents` guide from 22 KB to 3.4 KB and moved the full reference to
  `poros agents docs reference`. In an internal check with headless Claude Sonnet on a simulated
  RTX 4090 (6 tasks, 2 runs each; 2 runs of one task voided by the harness in both versions):
  32,842 input tokens per task vs 96,548 on 1.0.2 (-66%), 4.3 turns vs 7.3, 10/10 valid runs
  passed, 0 failed `poros` calls.
- Compact agent JSON output: `recipes` drops from 34 KB to 4.7 KB, `recipes show <id>` drops from
  36 KB to 2.3 KB (returning that recipe alone), floats are rounded, `loss_history` is dropped,
  `poros.job.v1` adds a `run` field (keeping `job_id`), and `data` reports issue counts by kind in
  place of each issue's `why`. An agent that read `loss_history` or `issues[].why` from 1.0.2 output
  needs updating.
- When a run may not fit, confirmation offers a shorter `--seq-len` that fits before `--force`.
- Setting aliases (`lr=`, `--lr`, `beta=`, and similar) return the corrected command.
- Download confirmation displays free disk space next to download size.
- Omitting a model offers five instruct models, starting with the smallest starter model.
- Unsupported model families (Llama, Mistral, Phi) are named in plain words alongside the families
  Poros trains.
- Piped `poros recipes` prints one line per recipe with its id.
- The settings screen displays the warmup steps a run will actually use (e.g. `4 (of 100)`).
- T4 and other pre-Ampere GPUs are refused immediately with the fix (an L4 or A100 runtime on Colab,
  or an Ampere or newer GPU), removing "start anyway"; `poros machine` names such a card as the
  reason it is not ready.
- Qwen4 docs and errors: docs mark `Qwen/Qwen4-35B-A3B-FP8` as validated and note that
  `Qwen/Qwen4-35B-A3B` (BF16) trains the same way but has not been measured (1.0.2 called both
  validated); plain `poros arch` description; merged-export errors match other Poros error wording.
- Colab notebooks: both notebooks stop as soon as a step fails, and their eval and export cells
  pass the run id that the notebook trained rather than `last`.
- `CONTRIBUTING.md` now welcomes outside pull requests, especially ports to more hardware (AMD
  GPUs, other GPUs and chips), and explains how accepted PRs land (brought into the source tree,
  credited, and closed with a link to the commit) and where a port starts in the code; added a
  "Hardware port" issue form and a PR template asking for tests, `ruff`, and real-hardware logs.

### Fixed
- Exports keep the base model's `tokenizer_config.json` (limited to the fields Poros allows at
  load), so `transformers` 4.x and `llama.cpp`'s GGUF converter load merged exports (fixing
  `AttributeError: 'list' object has no attribute 'keys'`).
- NVIDIA drivers too old for torch's CUDA build (PyPI torch uses CUDA 13, requiring driver 580 or
  newer) are now reported with the cause and fix in `poros machine` and before training instead of
  "No GPU".
- Dense merged exports on Colab, where PEFT refuses the preinstalled `torchao`, now report the
  fix (`pip uninstall -y torchao`) instead of the raw library error.
- Mac installation docs: replaced `pip install poros-train` (which failed on fresh Macs due to a
  missing `pip`, Homebrew's externally-managed Python, or Apple's Python 3.9) with installing `uv`
  (`curl -LsSf https://astral.sh/uv/install.sh | sh` or `brew install uv`) followed by
  `uv tool install --python 3.12 poros-train`, and added an "If the install fails" guide in
  `docs/install.md` covering each error and unsupported Intel / macOS 13 machines.
- A merged export on a Mac prints no torch "Redirects are currently not supported" warning.
- Dependencies: `filelock` 4.3 or newer is now required (older versions have security advisories).
- GPU out-of-memory errors from kernels such as Triton (`RuntimeError: Triton Error [CUDA]: out of
  memory` under `path=fast`) are now classified as `E_OOM` (exit 3) instead of `E_INTERNAL`
  (exit 1), so an agent knows to shorten `--seq-len` or change `path`.
- Lowered the automatic switch from `math` to memory-efficient attention (when
  `memory_efficient_attention` is unset) from 20% to 10% of GPU memory per fp32 score matrix,
  updating the pre-check to match. Because `math` holds four copies across forward and backward,
  in 1.0.2 a Qwen3.8-27B run on a 40 GB A100 peaked at 37.9 GB at `--seq-len 8192` (refused by
  the pre-check) vs 26.3 GB at 16384; at 8K it now peaks at 19.9 GB. Certified recipes and measured
  runs are unaffected; runs that now switch may differ slightly from 1.0.2, and resumed runs keep
  the kernel recorded in their checkpoint.

## [1.0.2] - 2026-12-04

Poros 1.0.2 adds Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen4-35B-A3B`) on Linux NVIDIA
GPUs and Macs, loading its tokenizer from shipped files with no remote code. Its per-layer
embedding table (about 20 GB) stays on disk and reads as needed, taking no GPU memory so the model
trains on a 24 GB card.

### Added
- **Qwen4-35B-A3B on Linux.** Validated on NVIDIA: `poros train Qwen/Qwen4-35B-A3B-FP8 --data FILE`
  (`qwen4`, `qwen4-35b`). RTX 4090 at 1,024 tokens (8 rows): 8.98 s, 16.1 GiB VRAM, 43.9 GB RAM,
  10.16 s at 2,048, 38.0 s at 4,096 on `sequential`.
- **Qwen4-35B-A3B on Macs.** Trains on a Mac without `--unvalidated`. On a 16 GB M4 it is
  `checked` at 128-token rows.
- **GPU kernels for Qwen4.** Default on NVIDIA for linear attention, sparse attention, 4-stream
  residual mixing, and experts (4-bit NF4 by default, or FP8 via `moe_expert_format: released` or
  `POROS_QWEN4_EXPERTS=released`). The FP8 expert kernel needs an `sm_89` or newer card (RTX 40
  series, L4, H100 and newer); on Ampere (RTX 30 series, A100) FP8 experts run through the slower
  decode path, and the NF4 default runs the fused kernels on every supported card. All paths
  (`sequential`, `efficient`, `fast`) and resumes match.

### Changed
- **Preflight checks on NVIDIA.** When an estimate (no measured run on this GPU) puts a run past
  the card, `poros train` now asks before starting instead of warning, and offers a shorter
  `--seq-len` that the check does not refuse. In `--json` or without a terminal, that is a
  question with exit code 2 until `--force`. The check never moves a run to a path it has no
  memory figure for.
- **WSL2.** Under WSL2, PyTorch's expandable segments are off unless the environment sets them.
- **Merged export.** A merged export into a folder that already holds one replaces it whole.

### Measured vs. estimated
- **Expert format.** Both checkpoints load experts as 4-bit (NF4) by default, and all RTX 4090
  figures above use NF4. On the RTX 4090 machine, FP8 experts took 58.9 GB of host RAM at 1,024
  tokens and passed a 64 GB limit at 2,048, while NF4 takes about half.
- **Hardware coverage.** Measurements come from one RTX 4090 and one 16 GB M4 Mac. Other NVIDIA
  cards and other Macs are planned from estimates.
- **BF16 checkpoint.** `Qwen/Qwen4-35B-A3B` always holds experts in 4-bit (NF4) and is not
  measured separately. Poros plans it as the same shape as the FP8 checkpoint.
- **Mac grade.** On a 16 GB M4 Mac, Qwen4-35B-A3B is `checked`, not `validated` (repeated runs
  matched, while full validation has not run on a Mac).
- **Scope.** Training updates the text part, while vision and the draft head are not trained.
- **Recipes.** Built-in recipes keep their 1.0.1 certifications (each on the machine `poros recipes`
  names) and were not all run again on 1.0.2. Four ran again on 1.0.2 and trained the same adapter
  as in 1.0.1: `first-run`, `support`, and `moe-30b` on the RTX 4090, plus `mac-first-run` on the
  16 GB M4 Mac. No speed or memory figures changed.

## [1.0.1] - 2026-12-01

Poros 1.0.1 adds Inkling 2 Mini on Linux NVIDIA GPUs and Macs, speeds up Qwen3.8-27B on 24 GB
cards, and adds an opt-in linear attention kernel plus automatic long-row memory controls. All 19
certification runs of the 18 built-in recipes re-ran and train the same adapters as in 1.0.0.

### Highlights

| What | Setting | 1.0.0 | 1.0.1 |
| --- | --- | --- | --- |
| Qwen3.8-27B, 1,024 tokens | defaults (`efficient` on 24 GB) | 28.9 s/update | 21.7 s/update (25% less time) |
| Qwen3.8-27B, 2,048 tokens | `linear_attention=kernel` (off by default) | 50.0 s/update, 12.5 GiB | 44.1 s/update, 8.7 GiB (12% faster, 30% less) |
| Inkling 2 Mini, 512 tokens | no extra flag | Not supported | 12.0 s/update |

RTX 4090 (24 GB), rank 16, 8 rows per update, single runs. Full figures are in the benchmark logs.

### Added
- **Inkling 2 Mini on Linux NVIDIA GPUs.** Supported and validated with no extra flag: run
  `poros train thinkingmachines/Inkling-2-Mini --data FILE`. Defaults use about 20.5 GiB system RAM
  on 24 GB, check free RAM, and offer `--store ssd:/path` for SSD. See [docs/moe.md](docs/moe.md).
- **Inkling 2 Mini on Macs.** Trains without `--unvalidated`, joins `poros models` (24 models in
  all), and exits 0 in `poros check` on 16 GB M4 and Linux NVIDIA. See [docs/moe.md](docs/moe.md).
- **GPU kernels for Inkling 2 Mini.** On NVIDIA GPUs after a card check, Inkling uses a
  memory-saving attention kernel (no full tokens-by-tokens matrix), fused experts, and NVFP4/MXFP8
  GPU decoding. Force `POROS_INKLING_ATTENTION=fused|eager` or `POROS_RELEASED_DECODER=torch`.
- **Opt-in linear attention kernel.** Dense Qwen3.5, 3.6, and 3.8 NVIDIA runs cut VRAM and step
  time at 2,048+ tokens via `linear_attention=kernel` or `POROS_LINEAR_ATTENTION=kernel` (suggested
  at 2,048+). See [docs/training.md#linear-attention](docs/training.md#linear-attention).
- **Long-row memory controls.** Dense NVIDIA runs add automatic memory-efficient attention via
  `memory_efficient_attention`, chunked `poros.Run` outputs via `chunked_head`, and opt-in Gemma
  loss via `chunked_softcap_loss`. Macs chunk via `mac_long_rows`. See [docs/api.md](docs/api.md).
- **Config path override.** `poros train CONFIG.yaml --path NAME` overrides a config's `path`.

### Changed
- **Automatic Inkling 2 Mini expert cache.** With no manual cache limit (`moe_expert_cache_gib`),
  the expert cache sizes itself to free GPU memory. See [docs/moe.md](docs/moe.md).
- **Smarter startup planning on NVIDIA GPUs.** Under tight GPU memory on dense models, Poros can
  keep inputs in system RAM, lower the block size (`block_size`) from 4 to 2 to 1, and reserve GPU
  headroom, recording why. Measured 24 GB Qwen3.8-27B runs end false warnings and pick `efficient`.
- **Out-of-memory hint.** At `block_size` 1, Poros now suggests shorter rows, not smaller blocks.

### Fixed
- **Model family lookup for pinned revisions.** With `--unvalidated` and a pinned revision, Poros
  now reads the model family from that revision and refuses pinned configs with no readable family.
- **Gemma 4 configs.** Non-numeric variant fields now show the unknown-family message, not a crash.
- **Agent CLI.** `poros agents data` suggests the right data path from any folder, missing data
  stops before model prompts, and `poros agents train` lists valid flags on unknown flags. Without
  an NVIDIA GPU, `poros machine` says `recipes` lists certified recipes and their machines.

### Measured vs. estimated
- **Inkling 2 Mini on Macs.** On a 16 GB M4 Mac its grade is `checked`, not `validated` (repeated
  runs matched, while full validation has not run on a Mac). 128-token rows are measured, 512-token
  rows train unmeasured, other Macs derive settings from the 16 GB M4, and Poros refuses 8 GB Macs.
- **Inkling 2 Mini on smaller GPUs.** Poros has no runs on a real 16 GB or 12 GB card yet. It plans
  these runs from 512- and 1,024-token RTX 4090 runs with part of the memory in use, estimates
  other GPUs, refuses cards under about 9 GiB free before download, and warns with an estimate past
  1,024 tokens on partly free cards.
- **Inkling 2 Mini scope and kernels.** Training covers the text part (skipping vision and the
  extra multi-token prediction head) and always uses `sequential`, so asking for `fast` or
  `efficient` stops before download with `E_CONFIG`. Over 100 updates, Inkling's attention matched
  standard attention (loss fell the same way, and the gap averaged about a tenth of standard
  attention's own run-to-run noise). Macs and CPUs use standard code, and resumes or evals keep a
  run's kernel choice.
- **Linear attention kernel.** About 14% slower at 1,024 tokens and no gain at 512. Results are
  close rather than identical to the standard implementation (held-out loss ended within 0.15% in
  two runs), and `sequential` can diverge from `efficient` or `fast`. Resumes keep their trained
  path (or switch `fast` to `efficient`) or stop with `E_CONFIG`.
- **Long-row memory controls.** `chunked_softcap_loss` stays on for Inkling 2 Mini, and
  `mac_long_rows` chunks attention and loss on Macs. With settings unset, runs past these
  row-length limits can train slightly differently from 1.0.0, and Poros records the choice.

## [1.0.0] - 2026-11-24

The first open-source release: fine-tune models bigger than your GPU.

The PyPI releases of July 2026, numbered below 1.0, were early previews. 1.0.0 does not continue
their commands or their checkpoints.

Inkling 2 Mini, a looped MoE model, is not supported yet.

### Added

- **Fine-tuning models larger than GPU memory.** The frozen base is kept in host RAM as NF4 and
  streamed through the GPU one block of layers at a time, with only the LoRA adapters resident.
- **`poros.Run`**: a training run you drive one step at a time (`forward_backward`,
  `optim_step`, `save`, `load`, `steps`, `evaluate`), with `poros.data` for chats, pairs and text,
  and `poros.losses` for the built-in losses or your own.
- **Objectives**: SFT, DPO, IPO, KTO, ORPO and SimPO, as short loops in `poros.recipes`, picked
  from your data or by name.
- **Four training paths**: `efficient` (the default), `fast`, `fast+cache` (a MoE model on the
  SSD store) and `sequential`, each training the same update. Block-major accumulation streams
  each block once a step for all its micro-batches.
- **Fused Triton kernels** for the dense NF4 LoRA compute and a MoE model's experts, the default
  on CUDA.
- **Checks before download.** Every run checks GPU memory, host RAM and disk before anything
  downloads, adapts what you left unset, and refuses only what cannot fit. `poros machine` checks
  the GPU, driver, RAM, disk and installed software; `poros recipes` lists the certified runs and
  the machine each ran on.
- **Checkpoints and resume**, from the CLI and from `poros.Run`.
- **A run resumes on another machine**, on CUDA and on a Mac. A checkpoint records its dataset
  file and a base model in a local folder by content, so the same file or folder at another path
  resumes and another is refused. A base named by its Hub id is pinned by its revision.
- **One run, one newest checkpoint.** `--resume-from latest` and `poros.Run.open` take the newest
  checkpoint of a folder's run, a run resumed from a checkpoint that names no run included, and
  refuse a folder that holds two runs.
- **MoE models**: Qwen3-MoE, Qwen3.5 / 3.6 MoE, Gemma 4 MoE, OLMoE, Qwen2-MoE and DeepSeek-V2,
  with the experts in host RAM or on an SSD expert store.
- **Held-out scores on every loop.** A run on the engine's own loop scores a file of held-out
  rows (`--eval FILE`, `eval_dataset`) before the first step, every `eval_steps`, at each
  checkpoint and after the last, as the recipe loops score theirs. The run's metrics carry the
  first score as `eval_loss_start`, and a checkpoint keeps its scores (`eval.json`,
  `eval_start.json`), so a resumed run reports the same start.
- **An optimizer for 16-bit expert adapters.** A MoE model's expert adapters are bf16, where plain
  AdamW drops an update smaller than a weight's last bit. `ExpertAdamW` computes each update in
  fp32 from the weight and a remainder it keeps beside it, and rounds the remainder and both
  moments up or down by bits keyed to the seed, the step and the tensor, so two runs of one
  config round the same way. Its fused kernels (Triton on CUDA, Metal on a Mac) are compared
  with the reference when the optimizer is built and used only where every bit agrees. Each
  checkpoint records the rule in `optimizer.json`.
- **Any model**: `poros arch`, `poros arch try`, `poros train --unvalidated` and `poros prove
  --unvalidated` take a family Poros has not validated from a first look to a validation pack.
- **Apple silicon Macs**, dense and MoE.
- **The CLI**: `machine`, `models`, `recipes`, `data`, `train`, `runs`, `eval`, `export` and `prove`,
  an interactive session, recipes with `poros recipes sync`, `--json` output for every command but `poros bench`,
  and `poros agents` for coding agents.
- **`poros export`**: a merged bf16 model for vLLM or TGI, or the adapter alone.
- **`poros bench`**: Poros against resident QLoRA, PEFT, Unsloth, Accelerate offload and
  DeepSpeed ZeRO-3 under one configuration.
