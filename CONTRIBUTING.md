# Contributing to Poros

Thanks for wanting to help. Poros is actively maintained, and we welcome pull requests,
especially ports to more hardware: AMD GPUs, other GPUs and chips, and more.

## What we'd love help with

Today Poros trains on NVIDIA GPUs (compute capability 8.0+, Linux) and Apple silicon Macs
(macOS 14+); Windows is not supported and WSL2 is untested. Maintainers aren't adding new
hardware backends themselves, so ports come from contributors. A port should match the
reference path within the test tolerances (how Poros moves weights must not change a run's
results) and include logs for its memory and speed figures.

## Before you start

Open an issue with the [hardware port form](https://github.com/Caistro-Labs/poros/issues/new/choose)
before starting a port or large change so two people don't duplicate work and we can agree on
the approach.

## Opening a pull request

- One topic per PR; `pytest` and `ruff check .` pass, and new behavior has a test.
- Real-hardware changes include `poros machine` output and run logs (we may not own the hardware).
- Contributions are under the project's license, Apache-2.0.
- CI runs for outside contributors start once a maintainer approves them.
- Target `main`; `nightly` is rewritten from our source tree each release and can't take PRs.

## How a pull request lands

Maintainers review PRs on GitHub. Because this public repo is generated from Caistro Labs' source
tree each release, an accepted PR is brought into that tree by a maintainer, ships in the next
nightly and release, and credits you with a `Co-authored-by` line on the commit and your GitHub
handle in `CHANGELOG.md`. The PR is then closed with a link to the commit rather than merged on
GitHub; maintainers handle all merges and closes.

## Where a port starts

- `poros/core/card.py`: GPU recognition, compute capability, and the bf16 check.
- `poros/preflight/`: pre-run checks (card, compute, GPU memory, host RAM).
- `poros/core/fused/` and `poros/core/compute.py`: Triton kernels and when they run (Triton also targets AMD ROCm).
- `poros/core/nf4_cache.py`: the NF4 dequantization cache, switched off on ROCm today.
- `poros/metal/`: the Apple silicon backend, an example of a complete second backend.
- `poros/validate/` and `poros prove <model> --unvalidated`: checks a new family or backend passes.

## Other ways to help

Report a bug, tell us what fit, or request a model family via the
[issue forms](https://github.com/Caistro-Labs/poros/issues/new/choose), or share ideas in
[Discussions](https://github.com/Caistro-Labs/poros/discussions).

Found a security problem? Please don't open a public issue: see [SECURITY.md](SECURITY.md).
