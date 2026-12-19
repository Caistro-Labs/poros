# Voice checkpoint qualification

These source-checkout commands train speech adapters against pinned public models. Ming uses its native flow and stop losses. VoxCPM2 uses the upstream diffusion and stop losses. Each run keeps its train manifest, held-out loss, parameter change, portable adapter, and paired speech files. Eight updates on the built-in recordings exercise the pipeline. Assessing voice quality requires a larger speaker and prompt set.

## Prepare speech

Start in this directory in a checkout with Poros installed. To use the source directly, run `export PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"`. Python 3.11 or newer and matching PyTorch and torchaudio builds are required. Training jobs may use the fixture's four LJSpeech utterances, two held-out utterances, and a separate reference. Their recording ID prefixes are disjoint. LJSpeech does not document independent recording sessions for these clips. Pretraining corpus overlap is unknown.

To use your own English speech, keep `train.jsonl`, `heldout.jsonl` and `reference.jsonl` in one directory. Each row needs `audio` and `text`. Supply a unique filename-safe `id` or use the filename stem. Paths are relative to the manifest. Include one enrollment recording in `reference.jsonl` and keep sessions separate as you prepare your splits.

```json
{"id":"studioA-001","audio":"session-A/001.wav","text":"The train leaves at noon."}
```

Pass `--corpus /path/to/manifests` to either staging command to select this data.

## Ming on CPU

The CPU path caches the encoder's posterior parameters and draws fresh latents for each training visit. It loads the frozen speech encoder, text-to-acoustic generator and waveform decoder in separate processes. The largest downloaded tensor file is roughly 1.4 GB. Allow space for the Python environment as well. Run from the repository checkout with Poros importable for `--streamed`.

```bash
python stage.py ming ./work --metadata-only
bash install_ming.sh ./work cpu
src=$(python -c 'import json; print(json.load(open("work/ming.json"))["source"])')
base=$(python -c 'import json; print(json.load(open("work/ming.json"))["base"])')
poros media lab run ming cpu --python ./work/ming-env/bin/python -- all "$src" "$base" ./work/recordings ./ming-cpu --streamed
```

The CPU recipe targets the final language block's Q and V projections, rank 8. Its PEFT directory can be attached to the released network's inner language model with `PeftModel.from_pretrained(network.model, adapter_directory)`. The sampling worker checks the reloaded adapter tensor by tensor, rebuilds the speaker reference and calls the upstream autoregressive sampler. The decoder writes 44.1 kHz speech. Cached and resident comparisons can use the same data, seed, and adapter scope. The `--streamed` option stages eight audio aggregator and eight flow DiT transformer blocks through Poros.

## VoxCPM2 on CPU

This path memory-maps the complete released checkpoint and waveform codec. It uses the upstream text, reference-speaker and acoustic conditioning, native diffusion and stop objectives, and trains both LM-to-DiT projections. Allow 5 GB for weights, plus the Python environment. The multi-process run exports a native adapter and synthesizes each held-out line twice in fresh processes, using the same enrollment, seed, and sampler settings. The decoder emits 48 kHz speech.

```bash
python stage.py voxcpm2 ./work
bash install_voxcpm2.sh ./work cpu
poros media lab run voxcpm2 train --python ./work/vox-env/bin/python -- ./work ./vox-cpu --device cpu --streamed --cache
```

The streaming path stages the base language model, residual language model, local acoustic encoder and flow transformer using Poros. CPU training uses bfloat16 autocast and keeps the waveform codec in float32. Held-out prompts and the enrollment recording are excluded from adapter updates.

## CUDA experiments

The two families use isolated environments. The full Ming GPU recipe trains Q and V adapters in every language block. Its `merged` directory is an upstream-compatible inference export. VoxCPM2 trains the two LM-to-DiT projections and writes the native `lora_config.json` and `lora_weights.safetensors` pair. Compare paths within one device and the same recipe. The GPU and CPU Ming recipes target different parameter sets.

```bash
python stage.py ming ./work
bash install_ming.sh ./work
./work/ming-env/bin/python ming.py ./work ./ming-baseline
./work/ming-env/bin/python ming.py ./work ./ming-cached --cache --streamed

python stage.py voxcpm2 ./work
bash install_voxcpm2.sh ./work
./work/vox-env/bin/python voxcpm2.py ./work ./vox-baseline
./work/vox-env/bin/python voxcpm2.py ./work ./vox-cached --cache
```

Ming's `--cache` retains the acoustic posterior. VoxCPM2's `--cache` stores deterministically packed text, reference and AudioVAE targets. Both caches are scoped to one run. Ampere and newer CUDA devices use bfloat16 autocast. Earlier CUDA cards run the experiment in float32. The scripts record the actual device and measured peak allocated bytes.

## VoxCPM2 component gates

With the official source at `$src` and the model directory at `$base`, run these gates independently. The first measures waveform-to-latent preprocessing with and without a disk cache. The second adapts the released acoustic DiT's output projection using the classifier-free branch and real preceding acoustic patches. It validates held-out native flow losses before and after fresh adapter reload. The full CPU and CUDA experiments above exercise text-conditioned cloning.

```bash
python frontend.py "$src" "$base" work/recordings/train.jsonl ./vox-frontend
python vox_acoustic.py "$src" "$base" "$base/model.safetensors" work/recordings ./vox-acoustic
```

[Upstream Ming training](https://github.com/inclusionAI/Ming-3.0-tts/tree/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/sft) · [Ming weights](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/tree/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9)

[Upstream VoxCPM2 training](https://github.com/OpenBMB/VoxCPM/blob/300e4260b509066151d623dc9c0aa922cf82232b/scripts/train_voxcpm_finetune.py) · [VoxCPM2 weights](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd)

## Score speech quality

Score rendered speech and the original human reading against the held-out transcripts and enrollment. This stage checks that both models rendered every held-out ID and matching text. Use a scoring environment with PyTorch, torchaudio, Transformers, jiwer and soundfile. Add `praat-parselmouth==0.4.7` for pitch and duration comparisons. Whisper tiny.en measures English intelligibility. WavLM measures similarity to the reference speaker. The output includes per-line transcriptions, errors, speaker scores, and corpus summaries.

```bash
poros media lab run voxcpm2 score -- ./work/recordings ./vox-cpu --delivery
poros media lab run ming score -- ./work/recordings ./ming-cpu --delivery
```

The default report is `quality.json` in the run directory. For offline scoring, provide `--local-asr` and `--local-speaker` pointing to downloaded copies of the pinned Whisper and WavLM checkpoints.

## Reproduce the Ming timing comparison

With prepared manifests from the CPU run, stage the two released training components and run a three-arm comparison from this directory. The benchmark times on-the-fly speech encoding, cached posterior training, and cached posterior training with Poros block streaming. It warms each method once and rotates the order across three measured trials. Each arm must produce identical per-step losses and adapter tensor checksums.

```bash
python ming_shard.py generator "$base/generator.safetensors"
python ming_shard.py encoder "$base/encoder.safetensors"
./work/ming-env/bin/python ming_benchmark.py "$src" "$base" ./ming-cpu benchmark.json
```

The recorded two-thread CPU run took a median 23.15 s for eight native updates, 11.74 s with cached posteriors, and 12.82 s with caching and 16 streamed acoustic blocks. Building the four-record cache took 3.37 s. Across the two held-out lines, Whisper tiny.en produced 5 word errors in 24 words for both the base and adapted models, and 6 errors for the human recordings. Mean WavLM speaker cosine was 0.9516 for the base and 0.9547 for the adapter. These measurements cover one speaker and one small English fixture. [Per-trial measurements and transcriptions](https://github.com/Caistro-Labs/poros-benchmarks/blob/main/docs/validation/media/media_voice_qualification/cpu-evidence.json)

## Compare delivery speed on unseen lines

For each held-out script, supply two rows with IDs ending in `-slow` and `-fast`. Keep the text, enrollment recording and integer seed fixed within the pair. Set `instruction` to the desired delivery. Generate both base and adapter readings, then run the paired timing test.

```bash
poros agents media lab run voxcpm2 direction -- ./vox-direction
poros agents media lab run ming direction -- ./ming-direction
```

Each result uses the saved waveform duration and includes the signed difference for every script. A positive difference means the slow reading lasted longer. Check the transcripts for omissions before attributing a shorter reading to delivery speed.
