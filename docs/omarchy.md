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

This adds Poros to the app list (`Super + Space`) without changing your config files. On Omarchy 4 it also writes the bar widget and prints the command to enable it; on Omarchy 3 it writes no widget and prints a Waybar module to add to `~/.config/waybar/config.jsonc`.

While a run trains, the widget shows its step, loss, and time left. Hover over it for the run card; click it to open `poros runs`. It checks every 10 seconds and hides when no run is live.

## Notifications

When a run or background job ends, a desktop notification reports whether it trained, stopped, or failed.

## Colors

The CLI uses your Omarchy theme's colors: its accent, text colors, and green, yellow, and red for results and warnings. Switching themes takes effect on the next command.
