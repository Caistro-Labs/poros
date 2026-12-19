# Poros media training

Train a media adapter on your own recordings, images or clips, then load it in a new process to render a held-out prompt. Python, the terminal picker and agent commands use the same trainers.

## Install

`pip install poros-train` is the only install. The first `poros media` command that trains, renders or checks a sample asks once. Then it installs the media packages into the environment Poros runs in, before the run starts. With PyTorch in place that is about 130 MB to download and 0.5 GB on disk. VoxCPM2 runs in its own environment, which Poros makes in its data folder in the same step. That adds about 110 MB to download and 0.5 GB on disk. A training run puts its model's download in the same question, with its size, and fetches only the files the model loads. `uv tool install poros-train` and a uv venv work the same way: Poros installs with uv there.

An agent gets the question as `poros.needs_input.v1` and exits 2. Its command is the same command with `--yes`. To install the packages up front, run `pip install 'poros-train[media]'`.

## Start

Run `poros media` in a terminal. Pick audio or visual, then a model and your data. Poros trains, then asks for a prompt and renders a sample with the new adapter.

```bash
poros media
poros media models audio
poros media train whisper --data speech.jsonl -o runs/asr
poros media transcribe runs/asr new-take.wav
poros media train sdxl --data photos.jsonl -o runs/style
poros media sample runs/style --prompt "a red bicycle in the style" -o bike.png
```

The subcommands are `train`, `sample`, `transcribe`, `repair`, `lab` and `models`. Each takes `--json` for one JSON result, and `poros agents media` runs the same commands for agents.

## Which models can I use?

| What you have | Models included | How to run |
| --- | --- | --- |
| A JSONL dataset for a built-in adapter | F5-TTS, VoxCPM2, MusicGen Small, AudioLDM, Stable Diffusion 1.5, FLUX.2 Klein Base, AnimateDiff, Wan 2.2 TI2V, LTX-2 | Choose the model under Audio or Visual. The training sheet shows its input fields and adapter folder. |
| Speech to text, or text to speech through Transformers | Whisper, wav2vec 2.0, Dia | `poros media train whisper --data speech.jsonl -o run`. See [Speech recognition and Dia](#speech-recognition-and-dia). |
| A Diffusers image or video model | SDXL, Stable Diffusion 3.5, FLUX.1, Chroma, Qwen-Image, PixArt-Sigma, Sana, Wan 2.1, LTX-Video, CogVideoX, HunyuanVideo | `poros media train sdxl --data images.jsonl -o run`. See [Image and video models](#image-and-video-models). |
| An architecture exposed through individual stages | Ming 0.5B, Pocket TTS, ACE-Step, plus extra stages for FLUX.2, Wan 2.2, Qwen-Image and Sana | Choose the family and inspect a stage's options. Each family lists exactly what it can run. |
| Another audio, image or video architecture | An installed extension or your own model port | Provide its training objective, conditioning and adapter handling. A Python port can stream its frozen blocks and publish stages to the same picker. |

A compatible local snapshot can replace a built-in base through `local_model`. A different
architecture needs its own port. The [Python media API](api.md#porosmedia) shows how to train,
sample and expose a port to both people and agents.

## Image and video models

One trainer covers these Diffusers pipelines. It reads the pipeline type from the checkpoint and refuses any other type by name. The pipeline encodes each caption itself, so its text encoders, masks and position ids are the ones it uses to render.

| ID | Pipeline | Default checkpoint | Proven on | Text encoder | Download |
| --- | --- | --- | --- | --- | --- |
| `sdxl` | StableDiffusionXLPipeline | stabilityai/stable-diffusion-xl-base-1.0 | L4, RTX 4090, T4 | two CLIPs | 14 GB |
| `sd3` | StableDiffusion3Pipeline | stabilityai/stable-diffusion-3.5-medium (gated) | L4, RTX 4090, with tensorart/stable-diffusion-3.5-medium-turbo | two CLIPs, T5-XXL | 16 GB (the turbo) |
| `flux1` | FluxPipeline | black-forest-labs/FLUX.1-dev (gated) | L4, RTX 4090, with ostris/Flex.1-alpha | CLIP, T5-XXL | 26 GB (Flex.1-alpha) |
| `chroma` | ChromaPipeline | lodestones/Chroma1-HD | L4, RTX 4090 | T5-XXL | 27 GB |
| `qwen-image` | QwenImagePipeline | Qwen/Qwen-Image-2512 | L4 | Qwen2.5-VL 7B | 58 GB |
| `pixart-sigma` | PixArtSigmaPipeline | PixArt-alpha/PixArt-Sigma-XL-2-1024-MS | L4, RTX 4090 | T5-XXL | 22 GB |
| `sana` | SanaPipeline | Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers | L4, RTX 4090; Sana 600M on a T4 | Gemma 2 2B | 13 GB |
| `wan-t2v` | WanPipeline | Wan-AI/Wan2.1-T2V-1.3B-Diffusers | L4, RTX 4090 | UMT5-XXL | 29 GB |
| `ltx-video` | LTXPipeline | Lightricks/LTX-Video | L4, RTX 4090 | T5-XXL | 28 GB |
| `cogvideox` | CogVideoXPipeline | zai-org/CogVideoX-2b | L4, RTX 4090 | T5-XXL | 14 GB |
| `hunyuan-video` | HunyuanVideoPipeline | hunyuanvideo-community/HunyuanVideo | L4, RTX 4090 | Llama 3 8B, CLIP | 42 GB |

"Proven on" means a real checkpoint trained ten LoRA steps, saved, reloaded in a new process, and rendered a held-out prompt with and without the adapter. Images ran at 512 pixels, video at 256 pixels and 17 frames, at the placement the memory plan picked. The L4 has 24 GB of GPU memory and its machine 52 GB of RAM; the T4 has 16 GB and 12 GB; the RTX 4090 has 24 GB. "Download" is what the default checkpoint fetches; for a gated one, the stand-in that was measured. The first training run asks before it downloads and gives the exact size. The text encoders run before training starts, in bf16 (see [Encoding](#encoding)). On a card without bf16, compute capability 7.5 such as a T4 or an RTX 20 series, the frozen base runs in fp16 and each run's loss is scaled, so small gradients survive; a step whose gradients overflow is skipped and the scale lowered. On a Colab T4 at 512 pixels, SDXL and Sana 600M trained this way and rendered a held-out prompt with and without the adapter; Stable Diffusion 1.5, MusicGen and Whisper train there in fp32. Every other media model needs compute capability 8.0 and is refused on older cards before anything downloads (`E_GPU_UNSUPPORTED`).

Each row is `{"image": "photo.png", "caption": "..."}` or `{"video": "clip.mp4", "caption": "..."}`, with paths relative to the manifest. Images and clips are center-cropped to a square `size` (default: the size the checkpoint's config states, 1024 for SDXL, PixArt-Sigma, Stable Diffusion 3.5 and Sana 1600M; else 512). Video takes `frames` and `fps` (defaults 17 and 16); the frame count must suit the model, for example 4n+1 for Wan, CogVideoX and HunyuanVideo and 8n+1 for LTX-Video.

```bash
poros media train sdxl --data photos.jsonl -o runs/style
poros media sample runs/style --prompt "a red bicycle in the style" -o bike.png
poros media sample runs/style --prompt "a red bicycle in the style" -o base.png --base
```

Put other settings in a JSON file and pass `--settings settings.json`, or pass them as keyword arguments to `poros.media.train`:

| Setting | Default | What it does |
| --- | --- | --- |
| `steps`, `rank`, `learning_rate`, `seed` | 100, 16, 1e-4, 42 | The LoRA on the denoiser's attention projections |
| `size`, `frames`, `fps` | the checkpoint's or 512, 17, 16 | Square crop size; video frame count and rate |
| `validation_data` | none | A held-out manifest. The run reports its loss before and after training. |
| `execution` | `auto` | Where the denoiser's frozen weights live. The CLI flag is `--placement auto\|resident\|stream\|ssd`. `auto` lets the memory plan pick (below). `resident` keeps them on the GPU. `streamed` keeps them in host RAM and copies blocks to the GPU as they run; on a card that holds the whole model and its activations it runs resident, since streaming would only add recompute. `ssd` keeps the blocks in a file on an SSD instead, so a denoiser larger than the machine's RAM trains (below). |
| `cuda_graphs` | `true` | A resident run with one adapter captures its training step as a CUDA graph once and replays it every step. The kernels and the values are the same; most of the per-kernel launch work is gone. A model that cannot be captured trains as before. |
| `store_path` | `~/.poros/sss` | `ssd`: the folder for the store file. Put it on a fast local SSD. |
| `keep_blocks` | `auto` | Streamed runs: how many blocks stay on the GPU. `auto` keeps as many as the plan has room for. `--keep-blocks N\|auto` |
| `prefetch` | 1 | Streamed runs: how many blocks are copied ahead while the current one computes. 0 copies each block when it is needed. `--prefetch N` |
| `vram_budget` | none | GiB of GPU memory this run may use. Use it to share a card. The plan stays inside it and the allocator refuses past it. `--vram-budget GiB` |
| `checkpoint_every` | 0 | Save a resume point every N steps. Running the same command again continues from it. |
| `checkpoint`, `revision`, `local_model` | the default above | Another Hub repo with the same pipeline type, its commit, or a local folder |

### Memory plan

Before step 1, Poros plans memory for the denoiser. It runs one forward and backward pass, streaming every block (the safest placement) unless the weights take under half the budget, and measures each block's weights and the activations it saves. From those it predicts the peak of each placement: resident, resident with recomputed activations, and streamed with a number of kept blocks. It picks the fastest one whose predicted peak is within the budget, less a headroom of 1 GiB or 8% of the card. If a step still runs out of memory before the first update, it moves to the next safer placement. The probe's random state is restored, so the run trains as it would without it.

On NVIDIA, the plan checks host RAM first, before any weights download. If the denoiser cannot sit in RAM beside the trainer, `auto` puts its blocks in an SSD store (below). Otherwise the run is refused with the RAM it needs.

`receipt.json` records the plan (`plan`: placement, kept blocks, predicted peak, each candidate's prediction and the probe's figures) beside the measured peaks: `encode_pixels_cuda_peak_allocated_bytes`, `encode_text_cuda_peak_allocated_bytes` and `cuda_peak_allocated_bytes` for training.

`--check` prints the plan and trains nothing. It downloads no model weights. If the weights are not on disk yet, it says so and gives the size a run would fetch. Once they are, it encodes the data and runs the probe. With `--json` or `poros agents`, it returns the placement, kept blocks, predicted peak, each candidate, the encode peaks, the image size and, for several runs, each run's adapter bytes. Its seconds per step are marked measured only when the probe ran the placement the plan chose; otherwise they are an estimate.

### SSD store

`--placement ssd` writes the denoiser's block weights to one file, one slab per block, the first time, a tensor at a time from the checkpoint. Later runs with the same checkpoint and precision reuse it. During training, blocks are read from the file into the GPU as they run, with the next one read ahead. Host RAM holds only the layers outside the blocks, the adapters and a small read buffer. It trains the same adapter as a streamed run. The memory plan still picks how many blocks stay on the GPU.

### Encoding

The VAE encodes one image or clip at a time, alone on the GPU. Then the text encoders run. Each one goes on the GPU whole if it is no larger than the budget and the denoiser's own weights. Otherwise it streams there a layer at a time, read from its files, so it never takes host RAM whole. The embeddings and latents go to disk, and every encoder leaves before the denoiser loads. So a large text encoder, such as UMT5-XXL for Wan or T5-XXL for FLUX.1, does not set the run's peak.

### Several runs on one card

Runs on the same base can share one copy of its weights. Each run has its own data, output, seed, learning rate, rank and held-out data. Everything else is shared: the base, placement, precision and step count. Poros refuses a run file that sets anything else.

```bash
poros media train sdxl --runs style-a.yaml style-b.yaml --settings shared.json
```

Each run file holds `data` and `output`, and may set `seed`, `learning_rate`, `rank` and `validation_data`. Paths are relative to the file. A settings JSON can hold the same list as `runs`. Streamed, each block is loaded once per step and every run's input passes through it before it is released, so the copy cost is paid once for all runs. Resident, the runs take turns on the one copy, so only one run's activations are held at a time. Each run trains the adapter it trains alone and gets its own `receipt.json`. `checkpoint_every` applies to one run at a time.

Placement, kept blocks, read-ahead, the SSD store, CUDA graphs and `--runs` change no values. With deterministic attention (PyTorch's math kernel, as Poros's GPU test runs them), each gives the same adapter byte for byte. The default fused attention is not deterministic, so two runs with the same settings differ in the last digits, whatever the placement. fp16 SDXL on a T4 is not reproducible run to run either.

The adapter is saved as `adapter/pytorch_lora_weights.safetensors`, which loads in Diffusers with `pipe.load_lora_weights`. PixArt has no Diffusers LoRA loader, so its adapter is a PEFT folder. Gated checkpoints, such as FLUX.1-dev and Stable Diffusion 3.5, need their license accepted on the Hub and an `HF_TOKEN`.

The text encoders and the denoiser are never in host memory together, in training or in sampling. Lumina 2, HiDream, CogView4, Mochi, Stable Audio and AudioLDM 2 are not supported by this trainer yet.

## Speech recognition and Dia

One trainer covers speech models that a Transformers processor prepares. Whisper and wav2vec 2.0 turn speech into text. Dia turns text into speech. Each row is `{"audio": "take.wav", "text": "the words in it"}`.

| ID | Model | Default checkpoint | What a run reports |
| --- | --- | --- | --- |
| `whisper` | Whisper, encoder-decoder | openai/whisper-large-v3-turbo | Held-out word error rate before and after |
| `wav2vec2` | wav2vec 2.0 and other CTC models | facebook/wav2vec2-base-960h | Held-out word error rate before and after |
| `dia` | Dia | nari-labs/Dia-1.6B-0626 | Held-out loss before and after |

```bash
poros media train whisper --data speech.jsonl -o runs/asr --settings asr-settings.json
poros media transcribe runs/asr new-take.wav
poros media transcribe runs/asr held-out.jsonl
poros media train dia --data lines.jsonl -o runs/voice
poros media sample runs/voice --prompt "[S1] A new line for the voice." -o line.wav
```

`asr-settings.json` can hold `{"validation_data": "held-out.jsonl", "checkpoint": "openai/whisper-small", "language": "sw"}`. Transcribing a JSONL of audio and text gives the word error rate with and without the adapter. The settings are `steps` (200), `batch_size` (8), `rank` (16), `learning_rate` (1e-4), `seed`, `language` (`en`, Whisper only), `validation_data`, and `checkpoint`, `revision` or `local_model`. These models stay on the GPU while they train. If the card runs out of memory, Poros halves the micro-batch and adds up the gradients, so each update still averages `batch_size` rows; this is how Whisper small trains on a T4. Set `checkpoint_every` to save a resume point every N steps; running the same command again continues from it. Dia lines start with a speaker tag such as `[S1]`; Poros adds `[S1]` when a line has none.

Other speech models are not supported. CSM is gated on the Hub. XTTS and CosyVoice are not Transformers models. Orpheus is a Llama model that predicts audio codec tokens: it trains as a language model on codec-token data, which Poros does not prepare.

## On a Mac

Media training runs on the GPU of an Apple silicon Mac. Nothing changes in the commands or
settings: on a Mac, the default device is the Mac's GPU (`mps`). Set `device` to `cpu` to use
the CPU instead.

A Mac's CPU and GPU share one memory, so streaming saves nothing there. The model stays on the
GPU. If the first update runs out of memory, the image, video, music and sound trainers retry
with gradient checkpointing. A Mac swaps before it runs out of memory, so the plan does not
wait for that: an image whose latent would outgrow the GPU resident trains with every block
recomputed. SDXL at 1024 on a 16 GB M4 does this; at 512 it stays resident. `execution: resident` keeps every block resident. The Diffusers image and video models, Whisper, wav2vec 2.0 and Dia
train in bf16. The Stable Diffusion 1.5, AnimateDiff, MusicGen and AudioLDM recipes keep fp32;
`train_dtype: bf16` halves their frozen weights.

A Diffusers image or video model is refused before it downloads when its denoiser, or its text
encoders and VAE together, would leave less than a quarter of the GPU's memory free. On a 16 GB Mac this
refuses every model with a T5-XXL or larger text encoder, and FLUX.1, Chroma, Qwen-Image and
HunyuanVideo. FLUX.2 Klein Base, Wan 2.2 TI2V, LTX-2 and VoxCPM2 do not train on a Mac's GPU:
their trainers are written for NVIDIA GPUs. With `device` set to `cpu` they run on the Mac's
CPU, slowly. The Triton kernel needs CUDA.

When other apps hold a lot of memory, a run near the GPU's limit swaps and slows down many
times. Close large apps before a run. [Speeds, memory and short before-and-after runs on a 16 GB
Mac](../benchmarks/media.md#on-a-mac).

## Choose a model

`poros media models` lists every media model. Add `audio` or `visual` for one kind, or a model's ID for its details.

```bash
poros media models audio
poros agents media models visual
poros media train f5-tts --data speech.jsonl --output voice-run
poros media train sd15 --data photos.jsonl --output image-run
poros agents media lab run flux prepare -- --help
```

Catalog results list dataset adapters under `adapters`. The `lab` field lists executable stages, including the additional stages available for FLUX, Wan, VoxCPM2 and LTX-2. For the FLUX and Wan qualification stages, set the train, validation and test
row limits and resolution explicitly. Qualification defaults use a small subset. For video,
also set the frame count and conditioning mode. Use a separate output root per experiment.

The visual qualification environment used Diffusers 0.38.0, Transformers 4.57.6, PEFT 0.18.1,
Hugging Face Hub 0.36.0 and Accelerate 1.12.0. In a separate environment with the PyTorch
build for your GPU, install those versions, `ftfy sentencepiece imageio imageio-ffmpeg`,
and the same Poros wheel with `pip install --no-deps PATH_TO_WHEEL`. Run
`poros media lab run flux prepare --python /path/to/visual-env/bin/python -- --help` from
your usual Poros environment.

### Dataset to adapter with FLUX, Wan, VoxCPM2 and LTX-2

| ID | One training row | Sampling a held-out example |
| --- | --- | --- |
| `flux` | `{"image":"front.png","caption":"A red carton on a white counter"}` | A new prompt renders a PNG. |
| `wan` | `{"video":"turntable.mp4","caption":"The carton rotates clockwise"}` | Supply the first frame of a new shot and a motion prompt. |
| `voxcpm2` | `{"audio":"take.wav","text":"These are the words I recorded."}` | Supply a new script, an optional reference recording and a delivery direction. VoxCPM2's trainer scores no held-out loss: `validation_data` is kept with the run, and the run says it was not scored. |
| `ltx-2` | `{"video":"cap.mp4","caption":"The cap opens with a sharp click"}` | Joint mode generates both tracks. Audio-to-video uses a supplied recording to condition the motion and provides that recording as the output soundtrack. |

Resolve asset paths relative to the manifest. Use a fresh run directory for each adapter. For LTX-2, the source clip must have aligned video and audio and cover the entire training window. Video needs no system FFmpeg: Poros uses the FFmpeg on PATH, else the build the media packages install (imageio-ffmpeg). Without `ffprobe`, the timing check reads each stream's start from its first decoded frame. A separate held-out shoot or recording lets you judge transfer to a new scene or script.

Use the PyTorch build for your accelerator. Poros installs the media packages beside it on first use. VoxCPM2 runs the upstream model in its own environment under `~/.poros/media/voxcpm2`, so its Transformers version can coexist with the LLM stack. Poros makes that environment on first use and reuses your PyTorch in it. `POROS_VOXCPM_PYTHON` names another interpreter instead.

The `scripts/` and `examples/media/` paths on this page are in the [Poros repository](https://github.com/Caistro-Labs/poros), not in the wheel. Run those commands from a clone. `poros media lab run` finds its own runners in either install.

```bash
poros media train flux --data photos.jsonl -o runs/sku
poros media sample runs/sku --prompt "The carton seen from above in daylight" -o overhead.png
poros media train wan --data turns.jsonl -o runs/motion
poros media sample runs/motion --first-frame first.png --prompt "Turn clockwise" -o turn.mp4
poros media train voxcpm2 --data actor.jsonl -o runs/actor
poros media sample runs/actor --prompt "Take a closer look." --direction "quietly" --reference-audio actor.wav -o line.wav
poros agents media train ltx-2 --data clips.jsonl -o runs/cap
poros media sample runs/cap --prompt "The cap opens with a click" -o cap.mp4
```

For audio-to-video, put `{"audio_mode":"audio-to-video","frames":49,"fps":24}` in `a2v.json`. Train with `--settings a2v.json` and supply `--reference-audio new-click.wav` when sampling. In Python, pass those same settings as keyword arguments. The clip length in frames must be eight times an integer plus one. Use `--local-model PATH` for a complete compatible local checkpoint.

When sampling a streamed FLUX or Wan adapter, Poros encodes the prompt, releases the text encoder, then loads the denoiser and VAE. The two stages share a host-memory budget. A Hub-backed run stores its resolved checkpoint commit. After caching that checkpoint, set `HF_HUB_OFFLINE=1` to render without a network connection. A local-checkpoint run uses the snapshot path recorded at training time.

For repeated FLUX or Wan fine-tunes, pass `feature_cache="features"` in Python or `{"feature_cache":"features"}` in the CLI settings. Poros stores each image or clip latent and each caption embedding separately. Changing one caption re-encodes that text once and reuses the visual latents. A new crop size invalidates visual latents while keeping compatible text embeddings. Even without a persistent cache, repeated paths and captions share features within one run. Each run reports the actual `vae_encodes` and `text_encodes`, the payload size of the unique feature tensors in `unique_feature_bytes`, along with `feature_cache_hit`, `training_seconds` and `total_seconds`. Use the last measure to include preparation in a throughput comparison.

LTX-2 accepts a separate evaluation manifest with `validation_data="held-out.jsonl"` in Python or the same field in the CLI settings JSON. Use a different recording for the held-out action. The run summary reports fixed-noise mean video loss before and after training. Joint mode also reports audio and summed losses. Loss changes and click timing measure different properties.

To check timing, identify the first visible contact on the rendered clip, counting from frame zero. For an isolated click, the scorer compares the audio attack to that frame's presentation timestamp. Pick the tolerance before comparing the base and adapted renders. For busy audio, annotate the decoded click sample independently and supply `--click-sample N`. A passing result tests the timing of that event.

```bash
poros media lab run ltx-2 sync -- cap.mp4 --contact-frame 12 --max-offset-ms 42
```

### Check and retry a generated sample

`poros agents media repair` checks an existing output. Give it a retry recipe and a fresh output path to make one additional render when the original fails. The original stays available for comparison. The JSON response records each evaluated file's SHA-256, measurements and the exact sampling options used. A completed check returns exit 0 with `status` set to `accepted` or `needs_retry`. Invalid inputs and unavailable evaluators return a command error.

For a product image, put `{"kind":"labels","targets":["CHEEZ-IT","ORIGINAL"]}` in the criteria file. The evaluator uses local Tesseract and Pillow to read four rotations. Use literal printed words that should be visible on this view. An OCR pass covers only those words.

```bash
poros agents media repair carton.png --criteria labels.json
poros agents media repair carton.png --criteria labels.json --retry render.json -o revision.png
```

For example, the retry file can contain `{"run":"runs/sku","prompt":"Front view of the carton, CHEEZ-IT ORIGINAL clearly visible","seed":42,"steps":50}`. Paths inside each JSON file resolve relative to that file. Preserve the original seed when comparing a prompt change. To test new weights, use the existing train command to create an adapter in a new directory and point the retry's `run` at it. Setting `base: true` explicitly tests the base model. The tool applies the same criteria to both samples and records failed candidates too.

| Criterion | Example | What a pass measures |
| --- | --- | --- |
| Speech | `{"kind":"speech","transcript":"Good morning.","reference":"enrollment.wav","max_wer":0,"min_speaker_cosine":0.90}` | The pinned English ASR and speaker encoder meet both caller-selected thresholds. The retry must use the same transcript. |
| Camera motion | `{"kind":"camera_motion","reference":"held-out-pan.mp4","min_trajectory_cosine":0.9,"max_relative_rmse":0.15}` | Coherent camera tracks match the reference direction and relative displacement. Object actions and identity need separate evaluation. |

Speech uses the existing Whisper and WavLM evaluator with PyTorch, torchaudio, Transformers, SoundFile and jiwer. Use the optional `local_asr` and `local_speaker` snapshot paths for offline scoring. Camera-motion scoring uses FFmpeg and OpenCV. Set `POROS_MEDIA_EVAL_PYTHON` to a prepared Python interpreter for either scorer. The core agent CLI loads these dependencies only when requested.

Inspect the input shapes and threshold ranges with `poros agents schema media-repair`.

Python accepts the same JSON paths or dictionaries through `poros.media.repair(sample, criteria=rule, retry=recipe, output="revision.png")`. Omit `retry` and `output` to score only. With a retry requested, an already passing original skips the render and returns `after: null`.

## Voice studio

Run from the repository root with paths in the YAML relative to the recipe.

```bash
poros agents media train examples/media/voice.yaml
poros media sample examples/media/runs/voice --prompt "A new line for the studio." --reference-audio speaker.wav --reference-text "The words spoken in speaker.wav." -o take.wav
```

Each speech row contains a path and its exact transcript, for example `{"audio":"session1/0003.wav","text":"Leave the light on."}`. The trainer downmixes to mono, resamples to 24 kHz and caches F5's 100-bin mel features on disk. Poros includes the MIT-licensed F5-TTS 1.2.0 DiT, flow matcher and tokenizer components used by this checkpoint. The media packages hold their runtime dependencies. The native flow-matching objective learns to fill a masked span given the transcript and the rest of the utterance. Poros freezes the 22-block backbone and trains attention adapters. Inference conditions on a reference recording and its transcript, generates new acoustic frames and decodes the continuation with the pinned Vocos vocoder.

Set `voice_feature_cache: .cache/voice-mels` in a voice recipe to reuse prepared mels across runs. The path is relative to the recipe. Clips with identical bytes reuse a single entry even if the filename or transcript changes. A changed recording or frontend gets a new entry. Without this setting each run writes temporary features. The training summary records `voice_feature_cache_hits`, `voice_feature_cache_misses` and `voice_feature_prepare_seconds` for the training and validation rows combined. This timer includes reading and verifying cached data and preparing transcripts.

For a consistent speaker, record clean takes in the intended register. For an expressive character, collect the same short scripts performed at different energy levels, pace and emotion. Hold out whole scripts and recording sessions. At synthesis, use a reference take that exhibits the target delivery. Keep the reference, prompts, solver steps, duration rule and seeds fixed when comparing the base with an adapted voice. Pass `--base` on the same sample command for the control. The CLI accepts recordings from 0.3 to 30 seconds and checks for silence and non-finite samples.

ElevenLabs' public recording guide informs the data collection workflow. Suno's public Bark work motivates testing expressive delivery and non-speech sounds separately. The implemented speaker model is the published F5-TTS checkpoint. Its **CC BY-NC 4.0** weights are for noncommercial research. Singing with lyrics and full-song composition require a separate music model.

- [F5-TTS model and weight license](https://huggingface.co/SWivid/F5-TTS)
- [ElevenLabs studio recording guidance](https://elevenlabs.io/docs/creative-platform/voices/voice-cloning/professional-voice-cloning)
- [Suno Bark](https://github.com/suno-ai/bark)

## Image, sound and motion

AnimateDiff combines the pinned spatial SD1.5 denoiser with the v2 motion adapter (`guoyww/animatediff-motion-adapter-v1-5-2`, revision `6167b88ffe39b4441fdf2113e77b99a6f56b7906`). Training updates only projections inside temporal attention. Use JSONL rows such as `{"video":"clips/cyclist.mp4","caption":"a cyclist rides down a rocky trail"}`. FFmpeg decodes a consecutive fixed-FPS window from the start of each clip. Segment long takes before training. Split by source video before extracting images or clips. The reference image and sound recipes follow below.

```bash
poros agents media train examples/media/video.yaml
poros media sample examples/media/runs/motion --prompt "a cyclist on a rocky trail" -o clip.mp4
poros agents media train examples/media/image.yaml
```


```bash
poros media train audio --data clips.jsonl --output runs/bells --steps 100
poros media sample runs/bells --prompt "a bronze bell in a quiet courtyard" -o bell.wav
poros agents media train image --data images.jsonl --output runs/posters --steps 100
poros agents media sample runs/posters --prompt "a green botanical print" -o poster.png
```

Training runs in the foreground. The agent commands return one JSON result and the process exit code. Use `poros agents schema media` for the result schema. Training progress is in `events.jsonl` inside the output directory, which appears when the run completes. Choose a new directory for each run.

## Data and weights

Each JSONL row has a caption and a file path relative to the manifest.

```json
{"audio":"clips/bell.wav","caption":"a bronze bell struck once"}
```

```json
{"image":"prints/fern.png","caption":"a green fern printed on cream paper"}
```

AudioLDM uses 16 kHz audio, the first input channel and 64 log-mel bins. Poros reads from the start of each clip, resamples, normalizes, then crops or pads to the training window (5.12 seconds by default). For long recordings, split clips and give each its own caption. A frozen CLAP text encoder conditions the U-Net on the caption. The VAE and vocoder convert between mel features, latents and waveform. This is caption-conditioned fine-tuning of the published model.

The image recipe corrects EXIF orientation, converts to RGB and center-crops to a square. Its CLIP text encoder and VAE stay frozen. Both recipes cache the VAE posterior and text conditioning on disk during the run. Every update draws a fresh latent, noise and timestep. The cache is temporary and grows with the number of rows. The base weights download on first use.

| Recipe | Base | Pinned revision |
|---|---|---|
| `audio` | `cvssp/audioldm-s-full-v2` | `feeb3d14203495a4b6ac0893cbdedb2159b4819c` |
| `image` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |

## Custom runs

Pass a YAML file for held-out scoring, model snapshots or execution settings.

```yaml
media: audio
data: clips.jsonl
validation_data: held-out.jsonl
output: runs/bells
device: cuda
execution: streamed
kernel: reference
steps: 100
rank: 8
learning_rate: 0.0001
seed: 42
audio_frames: 512
```

```bash
poros agents media train audio.yaml
poros agents media sample runs/bells --prompt "a distant bell" -o sample.wav --steps 25 --seed 42
```

Recipe paths resolve relative to the YAML. CLI path overrides resolve from the working directory. Set `local_model` to a compatible local Diffusers snapshot for offline training and keep that snapshot available for sampling. The adapter stores its base reference, revision, recipe and PEFT safetensors. Set `media: image` and `image_size: 512` for images. Both `image_size` and `audio_frames` take multiples of 32. CPU is available with `--device cpu`. On a Mac, the default device is the Mac's GPU. See [On a Mac](#on-a-mac).

## Residency and measurement

The recipe trainers default to `execution: auto`: the model stays on the GPU when its weights leave a quarter of the card free, and streams otherwise. The image and video trainer plans its memory instead ([Memory plan](#memory-plan)); VoxCPM2 streams by default, and Whisper, wav2vec2 and Dia stay on the GPU. `receipt.json` records the `placement` that ran. Streamed execution uses the Poros block manager to park frozen down, middle and up stages in host RAM. LoRA weights, boundary layers, skip connections and buffers stay resident. Backward recomputes each stage with its original RNG state. Training uses batch size one. Set `train_dtype: bf16` to halve frozen U-Net weight storage and transfer volume relative to fp32. LoRA weights, optimizer state, latent noising and loss stay fp32. The default training path and sample rendering use fp32. Sampling also streams U-Net stages. Other sampling components, including the vocoder or image checker, need room on the execution device.

Compare two fresh runs on the same hardware with identical data, seed, size, step count and rank. Set `execution: resident` on the control. Compare the step loss and gradient norm in `events.jsonl`, plus the final tensors in `adapter/adapter_model.safetensors`. The optional validation manifest measures denoising loss on fixed posterior samples, timesteps and noise before and after training. The adapter is published at completion. Set `checkpoint_every: N` to save a resume point every N steps, beside the output. Running the same recipe again continues from it, with the same optimizer state, data order and random state.

`receipt.json` records loop time, total time including preprocessing and saving, images or audio-window seconds per training second, process peak RSS, peak CUDA allocation, streamed transfer bytes, total staged weight bytes and largest stage bytes. The stage sizes exclude activations and resident components. Timing comparisons should include preprocessing separately. Clip padding counts toward audio-window seconds. Use held-out captions, fixed seeds and the same sampling settings for output comparisons.

`kernel: triton` opts into a Poros kernel that forms noisy latents and, for velocity prediction, the target in one pass. The reference path delegates both to Diffusers. Compare these settings on the same CUDA device before choosing the kernel for throughput. Media GPU measurements are in [the media measurements](../benchmarks/media.md).

## Repeatable lab runs

`python scripts/media/prepare.py ./media-data` downloads pinned LJ Speech and DAVIS excerpts, builds disjoint manifests and extracts image frames. The speaker split has 60 training recordings, six validation recordings, three test texts and one reference recording. DAVIS uses six training videos and two held-out videos. Three images can come from one clip; six held-out frames represent two independent source videos.

`python scripts/media/benchmark.py recipe.yaml ./comparison --repeats 3 --triton` launches each arm in a new process. It records the GPU and runtime versions, per-arm timings, peak allocation and tensor-by-tensor adapter differences from resident execution. The Triton arms run on supported NVIDIA hardware. For voice, the fused kernel calculates the interpolated signal, target flow and masked conditioning in one launch. For sound, image and video it calculates the noisy latent and optional velocity target. A failed arm is recorded with its exit code and log.

`scripts/media/score_speech.py` takes a manifest of generated and human recordings, an enrollment recording and an output JSON path. Install `jiwer` for scoring. It computes English corpus word error rate with Whisper tiny.en and speaker cosine with WavLM-SV. Include the real narrator as a control to expose errors in the recognizer. Small differences across a few prompts need a larger blind listening panel for interpretation.

## Text-to-music

The MusicGen recipe takes a different route through the same Poros trainer. A frozen 32 kHz EnCodec model turns a recording into four streams of discrete codes. The Poros training objective delays each stream by its codebook index, shifts the decoder inputs, and masks the unoccupied positions. Every source token appears once as a target. T5 encodes the caption once per clip. The Poros block manager streams the decoder layers and keeps the attention adapters resident. The optional Triton path uses the same chunked, frozen output-head cross-entropy as Poros LLM training with already-aligned codec targets.

```bash
python scripts/media/prepare_music.py examples/media/recordings
poros agents media train examples/media/music.yaml
poros media sample examples/media/runs/music --prompt "a lyrical instrumental waltz" -o waltz.wav
```

The research corpus script requires librosa and soundfile. Supply your own JSONL of audio paths and captions for a new music style. The window duration in the recipe sets the rendered duration. Training uses Meta's MusicGen Small checkpoint; its weights carry CC BY-NC 4.0. This recipe covers caption-conditioned music. Lyric alignment and long-song arrangement remain separate research tasks.

[AudioCraft training design](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md) · [checkpoint details](https://huggingface.co/facebook/musicgen-small)

For repeated updates on a small music catalog, set `music_target: codec_heads` and `cache_music_hidden: true`. Poros trains LoRA on the four output projections, stores the frozen decoder's final hidden states once per recording, and moves the decoder off the execution device for optimization. This uses disk proportional to the number of clips and codec frames. Use `cache_music_hidden: false` with the same target, seed and dtype for the uncached control. Both arms keep the frozen decoder in evaluation mode. Attention adaptation changes hidden states after each update and uses the normal execution path.

Reproduce the paired output-head benchmark with `python scripts/media/benchmark.py recipe.yaml cache-results --compare-hidden-cache --repeats 3`. The harness starts a fresh process for every arm and reverses execution order across repetitions.

[CPU timings, adapter parity and held-out scores](media-benchmarks.md)

## Qualifying additional media models

The experimental lab runs the pinned upstream model and writes its own artifacts for each stage.
List the stages present in this installation. For model-specific options pass `--help` after the
argument separator.

```bash
poros agents media lab list
poros media lab run ming stage -- --help
poros media lab run flux prepare -- --help
poros media lab run wan prepare -- --help
```

For a recorded product dataset, JSONL image rows take `image` and `caption`. Video rows take
`video` and `caption`. Resolve media paths relative to the manifest. Separate train, validation
and test recordings before extracting frames. For a matched FLUX experiment, use one feature
directory for the reference and Poros paths. Fresh processes keep their peak-memory counters
independent.

```bash
poros media lab run flux prepare -- --train sku/image-train.jsonl --val sku/image-val.jsonl --test sku/image-test.jsonl --output flux-run
poros media lab run flux resident -- --output flux-run --steps 8
poros media lab run flux streamed -- --output flux-run --steps 8
poros media lab run flux compare -- --output flux-run
poros media lab run flux sample -- --split test --output flux-run --arm streamed --denoising-steps 28
```

For the full-size Wan first-frame experiment, pass `--height 480 --width 832 --frames 49
--first-frame` to preparation and the shape and first-frame options to each training arm. Keep
the native frame rate, rank and learning rate in the run record. Reduced-resolution engineering
checks and original-geometry product tests have distinct scopes.

Voice dependencies differ across upstream releases. Select the Python interpreter for the
individual stage with `--python /path/to/voice-env/bin/python` before the separator. The voice
setup guide, manifests and environment installers accompany the runners. The training scripts
record the model/source revisions and evaluation outputs. In agent mode the stage writes
progress to stderr and returns the exit status in a `poros.media-lab.v1` result. For additional
detail see the JSON files in the model's output directory.

| CLI family | Operation |
| --- | --- |
| `ming` | Text-conditioned voice LoRA and acoustic conditioning cache. CPU supports a final-layer adapter and streamed acoustic blocks. |
| `voxcpm2` | Voice LoRA, native export and synthesis. Acoustic-only and frontend checks are individually addressable. |
| `flux` and `wan` | Frozen VAE and text preparation, matched native/streamed adapters and paired rendering. |
| `qwen-image` | Prepare real caption and image features, exercise a pretrained block or the streamed denoiser. |
| `sana` | Train a full randomly initialized image denoiser with frozen DC-AE and Gemma. Save and reload the denoiser. |
| `pocket-tts` | Train the audio generator from random initialization against a frozen codec. Load the saved generator for a new text. |
| `ace-step` | Stage ACE-Step 1.5 Base, train a conditional music adapter or measure frozen waveform encoding. |

Review the matched sample, quality score and native baseline for the specific checkpoint, data
and hardware before using a result to advertise throughput, fidelity or GPU capacity. The lab
commands are experimental and separate from the machine-certified recipe catalog.

For directed Ming synthesis, each held-out JSONL row may include an English `instruction` and
an integer `seed`. Give paired readings the same seed, enrollment and text, and a distinct
`id` for each direction. The base and adapted sample summaries retain the instruction and seed.

For sung ACE-Step qualification, pass a native vocal manifest with a separate `valid` recording
and a numeric BPM. Generate a tempo counterfactual with `--counterfactual-bpm` during CPU
feature preparation, then use the original and alternate conditioning during training.
The score stage transcribes the recordings with Whisper and estimates beat timing with librosa.
It includes the source vocal and click controls at each requested tempo.

```bash
poros media lab run ace-step score -- ./vocal/trained ./songs/manifest.json ./vocal/trained/song-scores.json
```

For a new FLUX shot, pass each held-out prompt to the text stage using `--prompt`. The GPU sample stage accepts `--prompt`, `--text-features`, `--height` and `--width`. It verifies the text encoder revision and generates a matched base/adapter pair with the same seed. Each prompt and resolution has a separate output directory. On CUDA the FLUX runner maps the original BF16 checkpoint and casts frozen blocks when it transfers them. It records model construction time, transfer bytes, peak allocation and held-out reload losses in the run summary.
