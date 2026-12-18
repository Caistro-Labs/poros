# Benchmark media training

Use the same dataset, source model revision, seed, resolution, rank and update count for each arm. Keep feature preparation, optimizer updates, validation and export timings separate. Report both elapsed training time and peak allocated device memory. Compare held-out losses after loading each exported adapter in a fresh process.

The [media benchmark report](../benchmarks/media.md) includes matched runs for voice, music, image and video, with the hardware, input sizes and measurement boundaries. It covers serial and batched LoRAs, simultaneous independent CUDA processes and streamed Qwen-Image training. Use the [media training guide](media.md) for model environments and data formats.

## Run on your hardware

Prepare FLUX or Qwen features, then create a jobs JSON file. Give each job a unique adapter name, seed, and feature directory. Paths in the jobs file are relative to that file. The capacity pilot tries the selected batch sizes and placements and ranks successful runs by measured aggregate updates per second.

```bash
poros media lab run flux capacity -- --jobs jobs.json --vram-gib 22 --batch-sizes 1 2 4 --placements resident 12 0 --steps 4 --output card-pilot
```

Use a fresh output directory. Inspect each trial's result, the out-of-memory outcomes and the measured throughput before choosing a placement. Report the full job time separately when comparing hardware or planning a longer run.

For a queue of short fine-tunes, add `--objective jobs-per-hour` and set `--steps` to the
planned updates per job. The pilot ranks candidates by completed adapters divided by measured
hours in a fresh worker, including startup, model loading, training, validation, export and
reload. It starts from prepared features and runs only the packed arm. OOM or failed candidates
receive no rate. The default `warm-updates-per-second` ranks steady-state update throughput.
Both rates appear in `capacity.json`. Reload verifies the adapter tensors and held-out loss;
evaluate generated output separately for quality.
