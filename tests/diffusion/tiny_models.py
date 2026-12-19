"""Shared by the media tests: reduced official Diffusers modules and the lab scripts' loaders."""

import importlib
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def script(monkeypatch, name, folder=SCRIPTS):
    """Import a lab script the way it runs: its own folder first on the path."""
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module(name)


def load_script(name):
    """A private copy of a lab script, without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def qwen_net(num_layers=1):
    from diffusers import QwenImageTransformer2DModel

    return QwenImageTransformer2DModel(
        in_channels=8, out_channels=2, patch_size=2, num_layers=num_layers, num_attention_heads=2,
        attention_head_dim=8, joint_attention_dim=12, axes_dims_rope=(2, 2, 4),
    )


def qwen_vae():
    from diffusers import AutoencoderKLQwenImage

    return AutoencoderKLQwenImage(
        base_dim=8, z_dim=2, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False],
        latents_mean=[0.0, 0.0], latents_std=[1.0, 1.0],
    ).eval()


def flux_net(**overrides):
    from diffusers import Flux2Transformer2DModel

    config = dict(
        in_channels=8, out_channels=8, num_layers=1, num_single_layers=1, num_attention_heads=2,
        attention_head_dim=16, joint_attention_dim=12, timestep_guidance_channels=8, mlp_ratio=2,
        axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    )
    return Flux2Transformer2DModel(**{**config, **overrides})
