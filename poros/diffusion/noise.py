"""DDPM training pairs. Diffusers owns the reference arithmetic and scheduler configuration."""

from __future__ import annotations


def training_pair(schedule, clean, noise, t, fused):
    prediction = schedule.config.prediction_type
    if prediction not in ("epsilon", "v_prediction"):
        raise ValueError(f"Unsupported diffusion target {prediction}")
    if fused:
        from poros.diffusion.noise_kernel import pair

        return pair(schedule.alphas_cumprod, clean, noise, t, prediction == "v_prediction")
    noisy = schedule.add_noise(clean, noise, t)
    target = noise if prediction == "epsilon" else schedule.get_velocity(clean, noise, t)
    return noisy, target
