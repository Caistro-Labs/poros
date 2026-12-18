# Installation

Poros installs from PyPI as `poros-train` (the package called `poros` is a different project).

```bash
pip install poros-train
poros machine
```

On a Mac, install with uv instead of pip. uv brings its own Python 3.12:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # or: brew install uv
```

Open a new terminal, then:

```bash
uv tool install --python 3.12 poros-train
poros machine
```

If the shell says `command not found: poros`, run `uv tool update-shell` and open a new terminal.

## Requirements

- Python 3.11 or newer.
- **Linux with an NVIDIA GPU of compute capability 8.0 or newer**, the cards with native bf16:
  Ampere (sm_80, sm_86: A100, A10, RTX 30 series), Ada (sm_89: RTX 40 series, L4, L40), Hopper
  (sm_90: H100, H200) and Blackwell (sm_100, sm_103, sm_120: B200, B300, RTX 50 series, RTX PRO
  6000).
- **Or an Apple silicon Mac on macOS 14 or later.** macOS 27.0 is refused (a torch matrix-multiply bug on that release).
- Windows is not supported. WSL2 is untested in this release.

Older cards (V100, T4, RTX 20 series) are refused before anything downloads (`E_GPU_UNSUPPORTED`),
a PyTorch build with no kernels for your card with `E_STACK_UNSUPPORTED` and the build to install,
and a machine with no CUDA GPU with `E_NO_CUDA`.

## Install

| Command | Installs |
|---|---|
| `pip install poros-train` | Poros and everything it trains with: torch, transformers, peft, and bitsandbytes off a Mac |
| `pip install "poros-train[bench]"` | the benchmark harness as well (matplotlib) |

Speech, music, image and video training need no other install. The first `poros media` run asks once, then installs its packages into the same environment ([Media](media.md#install)).

On Linux, it takes the releases Poros is tested on: torch 2.10 to 2.14, transformers 5.20 to
5.22, peft 0.19 to 0.20, bitsandbytes 0.43 to 0.50, accelerate 0.34 to 1.15, datasets 4.0 to 5.1,
safetensors 0.4 to 0.8. A Mac installs one exact set ([Poros on a Mac](mac.md#install-and-train)).

## If the install fails

- `zsh: command not found: pip`: macOS has no `pip` command. Use the Mac steps above.
- `error: externally-managed-environment`: this Python (Homebrew's or a Linux distribution's) blocks pip installs outside a virtual environment. On a Mac, use the steps above. On Linux, create a virtual environment with `python3 -m venv .venv && source .venv/bin/activate`, then run `pip install poros-train`.
- `ERROR: No matching distribution found for poros-train`: this pip belongs to a Python older than 3.11, such as macOS's Python 3.9 (`pip3 --version` shows which). On a Mac, use the steps above; on Linux, use Python 3.11 or newer.
- `No matching distribution found for torch==2.15.0`, or from uv `torch{sys_platform == 'darwin'}==2.15.0 has no wheels with a matching platform tag`: this Mac is an Intel Mac or runs macOS 13 or older. Poros needs Apple silicon and macOS 14 or later.

## Check your machine

```bash
poros --version
poros machine
poros recipes                              # the certified runs, and the machine each ran on
```

`poros machine` checks the GPU, the driver, host RAM, the disk and the installed packages before
anything downloads, says whether the machine is ready to train, and prints the next command.
[Exit codes](cli.md#json-output-and-exit-codes) lists when it exits
non-zero.

## Updating

```bash
poros update            # asks, then runs the upgrade for how Poros was installed
poros update --check    # the installed and latest versions, and the command; changes nothing
```

`poros update` runs `uv tool upgrade poros-train` for a uv tool install, `pipx upgrade
poros-train` for pipx, and `pip install -U poros-train` otherwise. While a run is going, it
refuses: update once the run ends.

Once a day Poros asks PyPI for the latest release in the background and, when there is a newer
one, says so in one line after a command. `POROS_NO_UPDATE_CHECK=1` turns that off; so do CI
and `HF_HUB_OFFLINE=1`.

## From source

```bash
git clone https://github.com/Caistro-Labs/poros.git
cd poros
pip install -e ".[bench,dev]"
pytest
```

[Contributing](https://github.com/Caistro-Labs/poros/blob/main/CONTRIBUTING.md) says how to report
a bug, a hardware result or an idea.

## The latest from main

PyPI has the stable releases. To install what is on `main` today:

```bash
pip install git+https://github.com/Caistro-Labs/poros
```

## Next

- [Quickstart](quickstart.md): train, evaluate and export an adapter.
- [Poros on a Mac](mac.md): the settings Poros picks on a Mac.
- [Coding agents](agents.md): let a coding agent run the fine-tune for you.
