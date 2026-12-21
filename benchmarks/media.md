# Media adaptation measurements

These runs use the same input files, checkpoint, seed, precision, update count and LoRA targets within each pair. Each arm starts in a fresh process. Timings include local checkpoint reads and preprocessing and exclude the initial network download. The CPU host was an AMD EPYC 9V74 with six training threads and a constrained host memory limit. Frozen-model compute used BF16 and trainable parameters used FP32.

## On a Mac

Measured on an Apple M4 with a 10-core GPU and 16 GB of memory, on macOS 27.2 with PyTorch
2.15.0, December 17. Peak memory is the process's peak footprint as macOS reports it, GPU memory
included. It counts memory PyTorch keeps cached, so it often sits near the GPU's limit, which is
13.3 GB on this Mac. During the later runs, other apps and the system held about 10 GB, so a
run near that limit swapped.

| Model | On a 16 GB Mac | Training | Peak memory |
| --- | --- | --- | --- |
| Whisper tiny | Trains | 1.15 updates a second, 8 clips each | 7.5 GB |
| Whisper small | Trains at `batch_size` 2. At 4 it reached the GPU's limit and swapped. At 8 it runs out of memory, and the error names a smaller batch | 0.75 updates a second | 9.7 GB |
| wav2vec 2.0 base | Trains | 1.43 updates a second, 4 clips each | 4.4 GB |
| Dia | Trains, but needs more memory than 16 GB and swaps | 92 s an update, 2 clips each | 15.6 GB |
| MusicGen Small | Trains and renders | 2.40 updates a second, 8 s clips | 4.8 GB |
| AudioLDM | Trains and renders | 5.14 updates a second | 2.8 GB |
| Stable Diffusion 1.5 | Trains and renders | 0.83 updates a second at 512 pixels | 12.7 GB |
| SDXL | Trains and renders at 512 pixels | 0.59 updates a second | 11.0 GB |
| SDXL at 1024 (its default) | Trains with every block recomputed, as the plan picks on this Mac (December 18) | 0.107 updates a second | 12.5 GB |
| Sana 600M | Trains and renders at 512 pixels | 1.85 updates a second | 10.5 GB |
| Sana 1600M (the default) | Trains at 512 pixels | 0.36 updates a second | 11.7 GB |
| AnimateDiff | Trains and renders at 256 pixels and 8 frames with `train_dtype: bf16`. In fp32 it runs out of memory | 0.46 updates a second | 13.0 GB |
| PixArt-Sigma, Wan 2.1, LTX-Video, CogVideoX | Refused: their text encoders need 9.7 to 11.6 GB | | |
| Chroma, Qwen-Image, HunyuanVideo | Refused: their denoisers need 17.8 to 40.9 GB | | |

Rendering one image at 512 pixels took 50 s with Stable Diffusion 1.5 and 43 s with SDXL, at 25
steps, and 25 s with Sana 600M at 20 steps. An 8-frame AnimateDiff clip took 47 s at 20 steps.
Each time includes loading the model.

Short runs on the same Mac show what training gives:

- Whisper small on FLEURS Swahili: 400 updates of 2 clips (rank 32, learning rate 5e-4) took 9
  minutes. The word error rate on 40 held-out clips went from 0.883 to 0.566.
- Stable Diffusion 1.5 on 48 Naruto images: 500 updates (rank 16, learning rate 1e-4) took 10
  minutes. On 12 held-out prompts, one seed each, CLIP's match to the prompt went from 0.298 to
  0.308. Its match to the held-out image went from 0.512 to 0.619, and rose on 11 of the 12.
- MusicGen Small: 100 updates on 24 clips took 42 seconds. The loss on two unseen tracks rose
  from 2.852 to 2.903, so these settings did not carry over to new music.

What runs on a Mac and what it refuses: [On a Mac](../docs/media.md#on-a-mac).

## Image and video trainer on NVIDIA

These runs use Poros 1.0.6's memory plan at its default placement. GiB here is bytes divided by
1024³.

Wan 2.1 1.3B on a Colab L4 (24 GB GPU, 52 GB RAM), at finetrainers' own example settings: 40
clips, 49 frames at 480 pixels, rank 32, learning rate 5e-5, 500 updates. The plan picked
checkpointed, with all 30 blocks kept, for a predicted 5.75 GiB.

| Stage | Peak |
| --- | --- |
| Encoding the clips | 1.57 GiB allocated |
| Encoding the captions (UMT5-XXL streamed from its files) | 1.97 GiB allocated |
| Training loop | 5.50 GiB allocated, 5.90 GiB reserved |
| Whole run, by nvidia-smi | 6.17 GiB |
| Host RAM | 37.0 GB |

An update took 7.68 s. Held-out loss on 7 clips went from 0.08025 to 0.07910. Finetrainers,
also checkpointed, peaked at 10.805 GiB allocated and 11.10 GiB by nvidia-smi.

Two SDXL runs on one base on an RTX 4090, 10 steps at 512 pixels: resident took 0.91 s a step.
Streaming with all 7 blocks kept took 1.96 s, because each block was recomputed in backward. So a
run asked to stream on a card that holds the whole model runs resident.

Every model on the release candidate, on a Colab L4 (24 GB GPU, 52 GB RAM): ten updates, a reload
in a new process, and a render with and without the adapter. Images ran at 512 pixels unless
marked, video at 256 pixels and 17 frames. "Card peak" is nvidia-smi during training. Ten updates
prove the path, not quality.

| Model | Placement the plan picked | Card peak, GiB | Seconds an update |
| --- | --- | --- | --- |
| sdxl (1024, its default) | resident | 13.17 | 0.80 |
| sdxl | resident | 7.61 | 0.43 |
| sd3 | resident | 8.00 | 0.35 |
| flux1 | checkpointed | 16.51 | 1.52 |
| chroma | checkpointed | 18.04 | 2.03 |
| qwen-image | streamed, 28 blocks kept | 22.03 | 4.41 |
| pixart-sigma (1024, its default) | resident | 7.97 | 0.89 |
| sana | resident | 4.79 | 0.17 |
| wan-t2v | resident | 7.34 | 0.48 |
| ltx-video | resident | 4.96 | 0.21 |
| cogvideox | resident | 7.32 | 0.46 |
| hunyuan-video | streamed, 44 blocks kept | 22.02 | 2.74 |
| Stable Diffusion 1.5 | resident | 5.21 | 0.32 |
| AnimateDiff | resident | 10.79 | 0.67 |
| FLUX.2 Klein Base | resident | 13.90 | 0.75 |
| Wan 2.2 TI2V | streamed | 13.96 | 3.50 |
| AudioLDM | resident | 1.45 | 0.19 |
| MusicGen Small | resident | 2.60 | 0.16 |
| F5-TTS | resident | 2.42 | 0.16 |
| Dia | on the GPU | 9.25 | 5.92 |
| VoxCPM2 | streamed | 9.57 | 0.85 |
| whisper-small | on the GPU | 6.36 | 0.54 |
| wav2vec2-base | on the GPU | 4.62 | 0.23 |

On a Colab T4 (compute capability 7.5, 15 GB), the models that train there in fp16 or fp32:

| Model | Card peak, GiB | Seconds an update |
| --- | --- | --- |
| sdxl (1024, its default) | 13.06 | 1.71 |
| sdxl | 7.50 | 0.64 |
| sana | 4.72 | 0.25 |
| Stable Diffusion 1.5 | 5.53 | 0.79 |
| MusicGen Small | 2.50 | 0.27 |

Whisper small at its default batch of 8 ran out of memory in one pass on the T4, so it trained in
micro-batches of 4: 9.09 GiB allocated, 3.94 s an update. Every other model was refused on the T4 in about 3 seconds, before anything downloaded. Two
community SDXL checkpoints (RunDiffusion/Juggernaut-XL-v9, which ships only fp16 files, and
SG161222/RealVisXL_V5.0) trained on both cards. A local Sana folder trained offline. No A100 was
available on Colab, so no A100 row is listed.

LTX-2 on its full weights, on the same L4 (52 GB RAM), December 18: 25 frames at 256 pixels with
sound, rank 16, ten updates. The download was 92.07 GB. The transformer streamed from host RAM:
4.52 GiB allocated on the GPU, 12.07 GiB by nvidia-smi, and 42.9 GiB of host RAM at the peak. An
update took 6.24 s; encoding the clips and captions first took 34 minutes. Held-out loss went from
1.6877 to 1.6859. After a reload in a new process, it rendered 12-step clips with and without the
adapter, each with 25 frames and a stereo soundtrack, in 24 and 25 minutes.

## Cached MusicGen output-head training

The frozen decoder produces the same hidden state each time it sees a given training example. Caching it once lets Poros update the four EnCodec output heads without repeating the decoder. This optimization applies when only the output heads change. Both runs used MusicGen Small, 128 updates, rank 16, learning rate 0.00002, seed 82, 4-second windows and one clip per update. The data had 24 training clips from four source recordings and seven validation clips from two other recordings.

| Repetition | First arm | Uncached loop (s) | Cached loop (s) | Uncached total (s) | Cached total (s) | Unequal adapter values |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Uncached | 43.11 | 2.87 | 57.78 | 28.26 | 0 / 196,608 |
| 2 | Cached | 49.73 | 3.02 | 66.33 | 27.27 | 0 / 196,608 |
| 3 | Uncached | 51.37 | 3.63 | 68.45 | 29.65 | 0 / 196,608 |

Across the three repetitions, caching reduced median update-loop time from 49.73 to 3.02 seconds. Including cache construction, validation and adapter export, median total time fell from 66.33 to 28.26 seconds. The held-out codec cross-entropy moved from 2.966245 to 2.966287 in both arms.

## Resident and streamed CPU training

| Model and workload | Resident updates/s | Streamed updates/s | Unequal final adapter values |
| --- | ---: | ---: | ---: |
| F5-TTS v1 Base, 48 updates | 0.475 | 0.295 | 0 / 2,883,584 |
| Stable Diffusion v1.5, 256 by 256, 48 updates | 0.680 | 0.512 | 0 / 3,188,736 |
| AnimateDiff v2, 4 frames at 128 by 128, 12 updates | 0.401 | 0.259 | 0 / 4,833,280 |
| MusicGen Small, attention LoRA, 32 updates | 0.739 | 0.535 | 0 / 6,291,456 |

For 8 video frames at 192 by 192, the streamed trainer completed 12 updates at 0.108 updates/s. The resident process was killed twice during training on this host. These CPU runs measured host execution. Accelerator allocation and transfer costs require separate GPU measurements.

## Held-out quality

| Workload | Before | After | Evaluation |
| --- | ---: | ---: | --- |
| Speech flow loss | 0.68576 | 0.68185 | 6 recordings from the enrolled narrator |
| Speech word error rate | 15.79% | 15.79% | 3 held-out utterances, Whisper tiny.en. Human recordings also scored 15.79% |
| Speech speaker cosine | 0.95322 | 0.95395 | Same utterances and enrollment audio, WavLM-SV. Human recordings scored 0.95572 |
| Image denoising loss | 0.11868 | 0.09228 | 6 frames drawn from 2 held-out source videos |
| Image CLIP prompt cosine | 0.23587 | 0.31442 | 1 prompt and seed at 256 by 256 |
| Video denoising loss | 0.23482 | 0.22476 | 2 held-out videos, 8 frames at 192 by 192 |
| Compact video mean frame-to-text cosine | 0.2254 | 0.2276 | 1 prompt and seed, 4 frames at 128 by 128 |
| Music attention cross-entropy | 2.96278 | 2.97169 | 7 clips from 2 held-out source recordings, NVIDIA L4, FP32 |

A separate 48-update replay using the packaged F5 runtime reproduced all 2,883,584 adapter parameters from the upstream F5-TTS 1.2.0 implementation exactly. The speech recipe trained on 6.51 minutes from one narrator. The visual metrics cover one generation seed, and the adapted image still crops the subject. The music row comes from an NVIDIA L4 run with MusicGen Small, 32 updates, rank 16, learning rate 0.0001, seed 82, 4-second windows and one clip per update. On unseen tracks, the music adapter left the loss almost unchanged: it rose 0.3%. These data support testing the training implementation and show the cost of different execution modes. Evaluating generalization to new speakers, listeners' preferences and long-form motion requires a larger evaluation.

## Reusing F5 acoustic features across jobs

The F5 acoustic-feature cache was tested on 60 training and six validation recordings. Three fresh processes per mode compared temporary features, an empty persistent directory and reuse of populated entries. Every warm preparation reused all 66 recordings. The mel tensors matched across all nine passes. A separate end-to-end training comparison produced identical adapters and held-out losses across the three modes.

The [measurement record](https://github.com/Caistro-Labs/poros-benchmarks/blob/main/docs/validation/media/f5-feature-cache-cpu.json) includes the timing of each run, process-level disk traffic, cache size, tensor digests, model revision and optimizer settings. The CPU host used an ext4 filesystem with OS page caching enabled. Each end-to-end arm ran once for four updates. Longer, repeated training runs are needed for a whole-job speed claim.

## Directed voice and full-model scratch qualification

On one LJSpeech narrator, Ming 0.5B and VoxCPM2 each trained eight adapter updates and synthesized two held-out scripts from the exported adapter. Compared with the base reference clone, Ming made the same 5 errors in 24 words, and VoxCPM2 the same 6. Mean enrollment similarity using WavLM increased from 0.9516 to 0.9547 for Ming and from 0.9664 to 0.9687 for VoxCPM2. Native online, cached resident and cached streamed Ming runs produced identical adapter tensors. Their median eight-update CPU times were 23.15, 11.74 and 12.82 seconds. Building the four-recording cache took 3.37 seconds.

In a separate crossover, each script used the same seed, enrollment and words with slow and fast delivery instructions. VoxCPM2 shortened both lines in both arms. Its adapted slow readings lasted 0.64 seconds longer on each line, with two ASR errors across the slow lines and three across the fast lines. Ming followed the direction on one of two lines in each arm. The Whisper transcript alignments contained zero deletions in every arm. This test measures pace on two scripts. It leaves emotion, multi-actor generalization and listener preference open.

| Full-model run | Training and reload | Held-out result |
| --- | --- | --- |
| Pocket TTS scratch generator | 89.45M trainable parameters, 64 updates, frozen public Mimi and train-only PCA | MSE 51.74 to 11.69. One unseen line had 92.3% WER and generation hit the duration cap. |
| Sana 512px scratch denoiser | 591.75M parameters from random initialization, four updates, frozen DC-AE and Gemma | Fixed validation MSE 2.4383 to 1.8835 with zero reload difference. Both samples show texture. Neither contained a recognizable box or exact package text. |
| ACE-Step 1.5 Base song adapter | Full 24-layer decoder, 2.75M trainable LoRA parameters, four updates on sung excerpts | Held-out MSE 0.7011 to 0.6984. Whisper recovered zero of four lyric words before and after adaptation. The 84 and 126 BPM prompts produced the same detected tempo. |

## Pretrained block comparisons on a Tesla T4

One native pretrained block plus its input and output layers used real cached product latents and zero text conditioning. Both arms began at the same adapter values. Timings give the mean of the final three synchronized training steps after the first update. These are single-trial subnetwork results.

| Subnetwork | Resident ms/step | Streamed ms/step | Resident peak allocated MiB | Streamed peak allocated MiB | Largest adapter difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLUX.2 Klein Base 4B | 24.58 | 270.21 | 872.44 | 871.56 | 2.30e-8 |
| Wan 2.2 TI2V 5B | 38.27 | 522.63 | 514.44 | 514.44 | 0 |

Both blocks fit easily in device memory. Streaming transferred 4.91 GB for FLUX and 3.27 GB for Wan across training and evaluation. Running these specific workloads resident was faster.

In a separate full-checkpoint FLUX.2 Klein Base 4B CPU run, 5 double-stream and 20 single-stream blocks used native VAE and Qwen3 text features from real YCB product views. Eight AdamW updates trained 4,177,920 adapter parameters in each arm. The two exported adapters were byte-identical at the tensor level. Across four held-out views, fixed-noise mean velocity MSE changed from 0.812470 to 0.812323. Package details and printed words are assessed on the rendered images.

The [machine-readable results](https://github.com/Caistro-Labs/poros-benchmarks/blob/main/docs/validation/media/media-qualification.json) include the timed GPU steps, voice pace controls, scratch runs and full-model FLUX parity.

The CUDA comparison also supports the full native FLUX and Wan models. Poros maps the original frozen checkpoint shards and casts each matrix when it transfers that block. Wan's FP32 modulation and normalization parameters stay resident. The resident baseline uses the same arithmetic and source tensors. CUDA peak allocated memory counts live PyTorch allocations. Download time, feature preparation and model construction are recorded separately when measured.

To repeat the fused-kernel measurements, run `poros media lab run kernels benchmark -- --output kernels.json` on CUDA. It times F5 masked interpolation and two DDPM velocity workloads against eager upstream arithmetic, checks every output, and alternates timing order. The report includes per-trial timings, shapes, device name and maximum absolute differences. These timings cover individual training operations.

A Qwen full-model adapter supports paired held-out renders through `poros media lab run qwen-image sample`. The command checks the native checkpoint, feature and adapter hashes, then renders both arms with the same seed using the published scheduler and decoder. Newly prepared caches include the native negative prompt. Older caches support conditional sampling with `--cfg 1`. See `-- --help` for stage arguments. Set `--paired-batch --resident-blocks 4` on the sample stage to decode the base and adapted images together. The receipt records the actual denoiser batch widths, per-run transfer volume and synchronized elapsed time.

## Independent adapter jobs on a shared FLUX backbone

The parallel trainer batches examples from different fine-tunes through one frozen denoiser. Each job owns its adapter, optimizer, noise seed, training examples and held-out scores. Gradients are summed across disjoint adapter parameters and clipped per job. Each exported PEFT directory contains one adapter. Jobs must use the same base revision and tensor dimensions.

Create jobs.json with entries like `{"name":"studio","features":"studio-run/features","seed":17}` and `{"name":"tabletop","features":"tabletop-run/features","seed":23}` in a JSON array. Relative cache paths resolve beside the manifest. Optional train_indices and val_indices select rows within a cache. Then run the serial and batched comparison on identical inputs.

```bash
poros media lab run flux parallel -- --jobs jobs.json --output comparison --mode compare --placement resident --steps 8
```

Use `--jobs-per-batch 4` to train a longer queue four at a time. `--vram-gib` caps PyTorch allocator memory. With `--placement streamed`, the same staged base block serves every active adapter. Set `--resident-blocks` to retain selected blocks between passes. The resulting JSON reports aggregate adapter updates per second, per-job before/after/reloaded losses, per-arm peak allocation and host-transfer bytes during training. Separate processes that load their own weights incur a different memory cost.

For single-adapter FLUX and Wan training, the streamed arm also accepts `--resident-blocks N`. Use a separate output directory for each measured operating point and the same features, seed, rank and steps.

To choose a configuration on your own card, run the same pilot under a fixed PyTorch allocator budget. The following example compares four independent adapters at three batch widths across full residency and two streaming configurations.

```bash
poros media lab run flux capacity -- --jobs jobs.json --vram-gib 22 --batch-sizes 1 2 4 --placements resident 12 0 --steps 4 --output card-pilot
```

Each candidate runs in a fresh process, trains every adapter, exports it, and verifies held-out loss after reload. The per-trial logs and `capacity.json` retain out-of-memory outcomes. A different failure stops the pilot and preserves earlier results. By default the pilot selects the highest warm aggregate updates per second. Add `--objective jobs-per-hour` to select the most exported, reload-verified adapters per hour over the full packed worker lifetime. Both rankings consider successful candidates only. Qwen-Image accepts the same capacity stage with `--model-dir` pointing to its checkpoint. Keep geometry, rank and prompts representative of production when comparing cards.

A trained adapter can use a different placement during rendering. For example, `poros media lab run flux sample -- --output flux-run --arm streamed --placement resident --split test` keeps the frozen denoiser on the GPU for repeated sampling steps when it fits. The sample metadata identifies both training and inference placement.

### Verified single-job GPU measurements

The Colab Tesla T4 loaded all 25 FLUX.2 Klein 4B blocks and trained on the same 256px feature cache, rank four and eight updates. The warm time is the median of updates two through eight.

| Frozen-weight placement | Peak allocated GiB | Warm seconds/update |
| --- | ---: | ---: |
| All resident | 7.40 | 0.474 |
| Keep 12 of 25 blocks resident | 4.16 | 2.264 |
| Stream every block | 0.96 | 3.993 |

Default GPU math produced a maximum resident/streamed adapter difference of 0.001033 at eight updates. A separate two-update repeat with deterministic math attention, autocast caching off and full-precision reductions produced identical exported adapter hashes and identical held-out losses. Use `--strict-math` on both training arms to select these settings. The eight-update strict repeat remains unmeasured.

The full Qwen-Image-2512 denoiser has 20,430,401,088 frozen parameters, equivalent to 38.05 GiB of BF16 weights. A rank-two LoRA update through all 60 blocks on the same T4 took 311.88 seconds at 256px, with 1.71 GiB peak allocated and 1.80 GiB reserved. The T4 used FP32 denoiser arithmetic. The Diffusers-native export reproduced its held-out flow loss exactly after reload. This run measures capacity and does not establish output quality at production resolution.

## Measured throughput for independent adapters

A single Colab Tesla T4 trained these independent LoRAs on 256 × 256 product images. Both arms used a single copy of the frozen base. Jobs had independent seeds, optimizer states, gradients and native exports. Each serial baseline used the same jobs, updates and placement as its batched run. Times include the first training round and exclude setup, validation and export. The peak covers training and held-out evaluation.

| Model | Placement | Adapter math | Jobs | Jobs per pass | Total updates | Serial s | Batched s | Aggregate speedup | Batched peak GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-Image-2512 20.43B | streamed | peft | 2 | 2 | 2 | 572.13 | 310.40 | 1.84× | 7.03 |
| FLUX.2 Klein 4B | resident | peft | 2 | 2 | 10 | 8.71 | 7.05 | 1.24× | 7.59 |
| FLUX.2 Klein 4B | resident | peft | 4 | 4 | 20 | 13.46 | 11.17 | 1.20× | 7.91 |
| FLUX.2 Klein 4B | streamed | peft | 4 | 4 | 16 | 324.10 | 131.72 | 2.46× | 1.33 |
| FLUX.2 Klein 4B | resident | peft | 16 | 16 | 48 | 33.64 | 36.86 | 0.91× | 9.86 |
| FLUX.2 Klein 4B | resident | peft | 16 | 4 | 48 | 33.64 | 26.97 | 1.25× | 8.66 |
| FLUX.2 Klein 4B | resident | peft | 16 | 8 | 48 | 33.64 | 29.21 | 1.15× | 9.06 |
| FLUX.2 Klein 4B | resident | batched | 16 | 16 | 48 | 33.64 | 20.01 | 1.68× | 9.92 |

The Qwen pair retained four of 60 blocks on the GPU. Training moved 152.24 GB of frozen weights to the GPU serially and 76.12 GB batched. Peak allocated memory increased from 6.79 to 7.03 GiB. Each native export reproduced its held-out loss exactly. The maximum between-arm loss difference was 1.79e-7. This was one update per job.

Sixteen FLUX jobs used rank four on 32 distinct training photos. The two loaders in a comparison saw the same data schedule. Native PEFT routing at width sixteen produced sixteen separately reloadable adapters, with lower throughput than the serial arm. Measure batch width on your target card. A 24 GiB limit alone does not predict speed, and these results do not validate independent processes, full-parameter training, or 1024 px quality.

Use the opt-in `--routing batched` setting to try batched matrix products for compatible, equal-rank LoRA layers. The default uses upstream PEFT routing. Each training receipt includes the actual number of optimized and native layer executions whenever batched routing was requested. Held-out validation and reload use the same native PEFT evaluation path for both training strategies.

On the same sixteen jobs at width sixteen, native PEFT took 36.86 s and batched LoRA matrix products took 20.01 s. The optimized path executed 360 layer calls and 0 native fallbacks. Each exported file reloaded exactly. The maximum fixed validation loss difference against the serial control was 0.000534058.

Four streamed FLUX LoRAs moved 235.55 GB of frozen weights across the host-to-device link in serial and 58.89 GB together. Each arm trained 16 optimizer updates. Wall time across those updates improved 2.46×, and peak allocated memory in the packed arm was 1.33 GiB.

### Two separate model processes

A resident 4B FLUX job and a streamed 5B Wan job ran in independent CUDA processes. They shared no model weights. FLUX completed eight rank-four image updates while Wan completed one rank-32, 49-frame 480 × 832 update. GPU-synchronized training windows overlapped for 4.84 s. Whole-device memory sampled by nvidia-smi peaked at 10.78 GiB. Both native adapters reloaded exactly. The maximum held-out loss differences from their solo controls were 0.000197 for FLUX and 5.07e-06 for Wan. This demonstrates process overlap on this input geometry. Individual GPU kernels may be time-sliced.

The fixed 6 GiB pilot measured four FLUX jobs. Full residency raised a CUDA out-of-memory error. The pilot continued and verified all four adapters with 12 of 25 frozen blocks resident, peaking at 4.53 GiB and delivering 0.689 warm updates/s. Replaying the `jobs-per-hour` objective on the same trials also selects that configuration: four exported and reload-verified adapters in 2,598.30 elapsed seconds, or 5.54 jobs/hour. It was the only completed candidate. The time includes waiting for the qualification lock on this shared T4 and excludes offline feature preparation.

## Direct media API checks

The public VoxCPM2 trainer ran the published checkpoint on CPU with a 3.07-second LJ Speech training recording, a different enrollment recording, and two rank-eight updates. The cached streamed arm traversed 60 frozen blocks and updated 49,152 parameters. Its exported weights matched the uncached resident arm byte for byte. Timed update loops took 31.40 and 37.43 seconds respectively. Both placement and caching varied in this single pair.

A new Python process resolved the pinned checkpoint, loaded the portable run and reproduced the adapted 48 kHz WAV byte for byte. Both the base clone and the adapter rendered “Good morning” with zero word errors. WavLM reference similarity decreased from 0.914 to 0.880 on that one script. [Checkpoint hashes, timings and per-render scores](https://github.com/Caistro-Labs/poros-benchmarks/blob/main/docs/validation/media/voxcpm2-direct-ljspeech.json)

Reduced native FLUX and Wan tests train both placements on the same local snapshot and reuse saved text and VAE features. Fresh-process CLI sampling produces a PNG from a new prompt and an MP4 from a new first frame. Tests compare decoded base and adapted outputs at the same seed and detect cache corruption.

For LTX-2, a reduced native Diffusers pipeline with both codecs, a Gemma text encoder and a vocoder trained on a nine-frame, 32 × 32 audiovisual clip. All 48 LoRA tensors matched exactly between resident and streamed training in both joint and audio-to-video modes. Holding the adapter, caption and seed fixed while changing the reference tone changed decoded video pixels. FFprobe found H.264 video and AAC audio after reload. These checks used reduced weights. The full checkpoint trained and rendered on an L4 (above); quality on independently annotated real cap clicks is not measured.

The click scorer was calibrated on two wood strikes and one gravel strike from two camera recordings in Owens et al.’s *Greatest Hits*. Frame annotations were chosen on muted video before examining the waveform. At a preselected 42 ms tolerance, all three original impacts passed (sound offsets +15.29, +17.39 and −19.09 ms). Shifting each soundtrack by 120 ms in either direction failed all six controls. The benchmark logs include a script that replays the nine checks against the hash-verified recordings. The visual annotation uncertainty is about one 30 fps frame. [Recordings, annotations and results](https://github.com/Caistro-Labs/poros-benchmarks/blob/main/docs/validation/media/recorded-impact-sync.json)

A reduced native LTX-2 also took eight updates on the two wood clips and evaluated fixed-noise denoising loss on the separate gravel recording. The joint objective moved from 2.84015 to 2.83678 and the audio-conditioned video objective moved from 1.75074 to 1.74520. This checks the held-out training path with recorded inputs. Production-weight audiovisual quality still requires a generated clip with an independently visible and audible impact.
