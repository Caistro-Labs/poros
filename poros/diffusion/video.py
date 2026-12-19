"""AnimateDiff v2 temporal-attention training on contiguous video clips."""

from __future__ import annotations

import subprocess

import numpy as np
import torch

from poros.core.errors import PorosDataError
from poros.diffusion.ffmpeg import ffmpeg

MOTION_ID = "guoyww/animatediff-motion-adapter-v1-5-2"
MOTION_REVISION = "6167b88ffe39b4441fdf2113e77b99a6f56b7906"


def pipeline(base, recipe):
    from accelerate import init_empty_weights
    from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter, UNetMotionModel

    dtype = torch.bfloat16 if recipe.train_dtype == "bf16" else torch.float32
    motion = MotionAdapter.from_pretrained(
        str(recipe.local_motion or MOTION_ID),
        revision=None if recipe.local_motion else MOTION_REVISION,
        variant="fp16",
        torch_dtype=dtype,
    )
    # The published checkpoints use the same parameter names as the composed model.
    # Assign their tensors directly to avoid materializing another full denoiser in RAM.
    with init_empty_weights(include_buffers=False):
        unet = UNetMotionModel.from_unet2d(base.unet, motion, load_weights=False)
    unet.load_state_dict(
        {**base.unet.state_dict(), **motion.state_dict()}, strict=True, assign=True
    )
    scheduler = DDIMScheduler.from_config(
        base.scheduler.config,
        clip_sample=False,
        beta_schedule="linear",
        timestep_spacing="linspace",
        steps_offset=1,
    )
    return AnimateDiffPipeline(
        vae=base.vae,
        text_encoder=base.text_encoder,
        tokenizer=base.tokenizer,
        unet=unet,
        motion_adapter=None,
        scheduler=scheduler,
    )


def frames(asset, size, count, fps):
    filters = (
        f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    )
    try:
        result = subprocess.run(
            [
                ffmpeg(),
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(asset),
                "-an",
                "-vf",
                filters,
                "-frames:v",
                str(count),
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise PorosDataError(f"FFmpeg could not decode {asset}: {exc}") from exc
    if len(result.stdout) != count * size * size * 3:
        raise PorosDataError(f"{asset} needs {count} consecutive frames at {fps} fps")
    array = np.frombuffer(result.stdout, dtype=np.uint8).reshape(count, size, size, 3).copy()
    return torch.from_numpy(array).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def encode(pipe, asset, r, device):
    pixels = frames(asset, r.image_size, r.video_frames, r.video_fps)
    means, stds = [], []
    for part in pixels.split(2):
        posterior = pipe.vae.encode(part.to(device=device, dtype=pipe.vae.dtype)).latent_dist
        means.append(posterior.mean.float().cpu())
        stds.append(posterior.std.float().cpu())

    def clip(parts):
        return torch.cat(parts).transpose(0, 1).unsqueeze(0).contiguous()

    return clip(means), clip(stds)


def encode_mp4(frames, fps):
    width, height = frames[0].size
    pixels = b"".join(frame.convert("RGB").tobytes() for frame in frames)
    return subprocess.run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ],
        input=pixels,
        capture_output=True,
        check=True,
    ).stdout
