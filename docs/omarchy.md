# Poros on Omarchy

[Omarchy](https://omarchy.org) is a desktop built on Arch Linux and Hyprland. Poros trains on it like any Linux machine with an NVIDIA GPU, and integrates with the desktop: a bar widget, completion notifications, a launcher entry, and your theme's colors.

## Install

```bash
uv tool install --python 3.13 poros-train
poros machine
```

This installs Poros with its own Python 3.13 and checks that the machine is ready. Omarchy installs the NVIDIA driver for your card, while Arch ships Python 3.14 (Poros is tested on 3.11 to 3.13) and blocks `pip install` outside a virtual environment.

Omarchy 4 includes `uv`. On Omarchy 3, install `uv` before running the command above:

```bash
omarchy-pkg-add uv
```

To update Poros later:

```bash
uv tool upgrade poros-train
```

## Bar widget and launcher

```bash
poros omarchy install
```

This adds Poros to the app list (`Super + Space`) without changing your config files. On Omarchy 4 it also writes the bar widget and its panel, and prints the command to enable them (`omarchy plugin enable caistro.poros --section right`); on Omarchy 3 it writes no widget and prints a Waybar module to add to `~/.config/waybar/config.jsonc`.

On Omarchy 4 the widget and panel use your active Omarchy theme colors. When idle, the widget shows the Poros mark. While a run trains, it shows the step, loss, and time left over a thin progress line; after a run ends, it shows the outcome and final loss for two minutes. Click it to open the panel:

- the active run at the top: model name and state, loss, step, time left (or time taken once ended), a loss curve that fills across the run, and peak VRAM, with Stop and Open in terminal
- New run (folded while a run is showing, open when idle): pick a model (marked `fits` or `won't fit` for this machine), a `.jsonl` path (with recent files listed), and steps (leave blank for `auto`). Poros checks the setup before starting, asks before downloading a model, and runs it in the background
- Recent: the last runs with name, state, and final loss; click one to open it in a terminal

After you update Poros, run `poros omarchy install` again.

On Omarchy 3, the Waybar module shows the live run's step, loss, and time left; click it to open `poros runs`.

## Notifications

When a run or background job ends, a desktop notification reports whether it trained, stopped, or failed.

## Colors

The CLI uses your Omarchy theme's colors: its accent, text colors, and green, yellow, and red for results and warnings. Switching themes takes effect on the next command.
