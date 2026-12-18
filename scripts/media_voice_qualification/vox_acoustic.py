"""Exercise the native VoxCPM2 classifier-free acoustic decoder on recorded target latents.

This component gate trains the released acoustic decoder's output projection on its
unconditional branch. It consumes real history patches and has no text or LM input.
"""

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch
from frontend import encoder_model, recording
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def latents(source, base, manifest):
    vae = encoder_model(source, base)
    values = {}
    with torch.no_grad():
        for split in ("train", "heldout"):
            for row in [
                json.loads(line) for line in (manifest / f"{split}.jsonl").read_text().splitlines()
            ]:
                z = recording(vae, Path(row["audio"]))[0]
                z = (
                    z[:, : z.shape[1] // 4 * 4]
                    .reshape(z.shape[0], -1, 4)
                    .permute(1, 0, 2)
                    .contiguous()
                )
                values[split, row["id"]] = z.bfloat16()
    return values


def decoder(args):
    from accelerate import init_empty_weights
    from modules.layers.lora import LoRALinear
    from modules.locdit import CfmConfig, UnifiedCFM, VoxCPMLocDiTV2
    from modules.minicpm4.config import MiniCPM4Config

    cfg = json.loads((args.base / "config.json").read_text())
    shape = cfg["dit_config"]
    lm = MiniCPM4Config(**cfg["lm_config"])
    lm.hidden_size = shape["hidden_dim"]
    lm.intermediate_size = shape["ffn_dim"]
    lm.num_attention_heads = shape["num_heads"]
    lm.num_hidden_layers = shape["num_layers"]
    lm.kv_channels = shape["kv_channels"]
    lm.vocab_size = 0
    with init_empty_weights(include_buffers=False):
        dit = VoxCPMLocDiTV2(lm, in_channels=cfg["feat_dim"])
    with safe_open(args.weights, framework="pt", device="cpu") as file:
        prefix = (
            "feat_decoder.estimator."
            if "feat_decoder.estimator.out_proj.bias" in file.keys()
            else ""
        )
        dit.load_state_dict(
            {
                k.removeprefix(prefix): file.get_tensor(k)
                for k in file.keys()
                if k.startswith(prefix)
            },
            assign=True,
            strict=True,
        )
    dit.requires_grad_(False)
    # Keep adapter matrices in fp32. Autocast computes their projection in bf16.
    dit.out_proj = LoRALinear(dit.out_proj, r=4, alpha=8)
    cfm = CfmConfig(**shape["cfm_config"])
    cfm.training_cfg_rate = 1.0
    return UnifiedCFM(cfg["feat_dim"], cfm, dit, mean_mode=False)


def native_loss(model, z):
    current, history = z[1:], z[:-1]
    conditioning = current.new_zeros(len(current), 2048)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return model.compute_loss(current, conditioning, cond=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "base", type=Path, help="Directory with the published config.json and audiovae.pth"
    )
    p.add_argument(
        "weights",
        type=Path,
        help="Released model.safetensors or its exact feat_decoder.estimator subset",
    )
    p.add_argument("recordings", type=Path, help="Directory created by stage.py")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.source / "src/voxcpm"))
    data = latents(args.source, args.base, args.recordings)
    gc.collect()
    torch.manual_seed(41)
    model = decoder(args)
    params = {n: v for n, v in model.named_parameters() if v.requires_grad}
    initial = {n: v.detach().clone() for n, v in params.items()}

    @torch.no_grad()
    def evaluate():
        vals = []
        for (split, _), z in data.items():
            if split == "heldout":
                torch.manual_seed(900 + len(vals))
                vals.append(float(native_loss(model, z)))
        return vals

    before = evaluate()
    train = [(k[1], v) for k, v in data.items() if k[0] == "train"]
    optim = torch.optim.AdamW(params.values(), lr=1e-4)
    log = []
    for step in range(8):
        name, z = train[step % len(train)]
        torch.manual_seed(101 + step)
        optim.zero_grad(set_to_none=True)
        loss = native_loss(model, z)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optim.step()
        log.append(
            {
                "step": step + 1,
                "clip": name,
                "loss": float(loss.detach()),
                "gradient_norm": float(norm),
            }
        )
    after = evaluate()
    delta = math.sqrt(
        sum(float((v.detach() - initial[n]).double().square().sum()) for n, v in params.items())
    )
    if not math.isfinite(delta) or delta == 0 or not all(math.isfinite(x) for x in before + after):
        raise RuntimeError("Nonfinite or unchanged qualification run")
    path = args.output / "acoustic-output-lora.safetensors"
    save_file({n: p.detach().contiguous() for n, p in params.items()}, str(path))
    del model, optim, params
    gc.collect()
    model = decoder(args)
    fresh = {n: p for n, p in model.named_parameters() if p.requires_grad}
    restored = load_file(str(path))
    if set(fresh) != set(restored):
        raise RuntimeError("Missing reloaded parameter")
    with torch.no_grad():
        for n, p in fresh.items():
            p.copy_(restored[n])
    replay = evaluate()
    if after != replay:
        raise RuntimeError(f"Reload changed heldout scores: {after} vs {replay}")
    report = {
        "scope": "VoxCPM2 acoustic decoder classifier-free branch only; no text synthesis",
        "weights_revision": "7936080b41163874f38610f46f438e2c0757f9fd",
        "source_revision": "300e4260b509066151d623dc9c0aa922cf82232b",
        "device": "cpu",
        "torch": str(torch.__version__),
        "threads": 2,
        "autocast": "bf16",
        "trainable": sum(p.numel() for p in fresh.values()),
        "adapter_delta_l2": delta,
        "steps": log,
        "heldout_ids": [k[1] for k in data if k[0] == "heldout"],
        "heldout_before": before,
        "heldout_after": after,
        "heldout_reloaded": replay,
    }
    (args.output / "acoustic.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
