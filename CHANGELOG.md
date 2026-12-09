# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
