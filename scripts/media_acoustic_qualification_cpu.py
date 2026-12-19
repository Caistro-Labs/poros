"""Run the released ACE-Step Base CPU path in weight-bounded phases (Linux, BF16)."""

import argparse
import ctypes
import gc
import hashlib
import json
import math
import mmap
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import requests
import soundfile as sf
import torch
from media_acoustic_qualification_base import BASE, CODE, FIELDS, SHARED, digest, labeled_files
from safetensors.torch import load_file

BASE_URL = f"https://huggingface.co/ACE-Music/acestep-v15-base/resolve/{BASE}/model.safetensors"


def verify_base_code(root):
    expected = {
        "apg_guidance.py": "0448a3436bb42b0a667a4090087dd688e65229fb",
        "configuration_acestep_v15.py": "965a1b73afb1c89d0959c7d80691e487fdfde505",
        "modeling_acestep_v15_base.py": "0f8cf5060b75a246f70f805133737a3b421e4483",
        "config.json": "ba68842e7207fe015ef7bca698e40f12dc13241d",
    }
    for name, checksum in expected.items():
        data = (root / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != checksum:
            raise ValueError(f"Native Base source file differs from pinned revision: {name}")


def fetch_range(first, last):
    url = f"{BASE_URL}?poros_range={first}-{last}"
    for attempt in range(4):
        try:
            response = requests.get(
                url, headers={"Range": f"bytes={first}-{last}"}, timeout=(15, 120)
            )
            response.raise_for_status()
            if response.headers.get("Content-Range") != f"bytes {first}-{last}/4787825604":
                raise ValueError(f"Unexpected HTTP range metadata for {first}-{last}")
            if len(response.content) != last - first + 1:
                raise IOError("Truncated HTTP range")
            return response.content
        except (requests.RequestException, IOError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def stage_conditioning_assets(root):
    from huggingface_hub import snapshot_download

    snapshot_download(
        "ACE-Music/Ace-Step1.5",
        revision=SHARED,
        local_dir=root,
        allow_patterns=["Qwen3-Embedding-0.6B/*", "vae/*"],
        max_workers=2,
    )
    snapshot_download(
        "ACE-Music/acestep-v15-base",
        revision=BASE,
        local_dir=root / "acestep-v15-base",
        allow_patterns=["*.py", "config.json", "silence_latent.pt"],
        max_workers=2,
    )
    verify_base_code(root / "acestep-v15-base")


def stage_subset(root, part):
    dest = root / f"{part}.safetensors"
    if dest.exists():
        return dest
    header_length = struct.unpack("<Q", fetch_range(0, 7))[0]
    raw = json.loads(fetch_range(8, 7 + header_length))
    keep = {
        k: v
        for k, v in raw.items()
        if k.startswith(part + ".") or (part == "decoder" and k == "null_condition_emb")
    }
    ordered = sorted(keep, key=lambda k: keep[k]["data_offsets"][0])
    header, runs = {}, []
    cursor = 0
    for key in ordered:
        entry = keep[key]
        start, end = entry["data_offsets"]
        header[key] = dict(entry, data_offsets=[cursor, cursor + end - start])
        if runs and runs[-1][1] == start:
            runs[-1][1] = end
        else:
            runs.append([start, end, cursor])
        cursor += end - start
    serialized = json.dumps(header, separators=(",", ":")).encode()
    serialized += b" " * (-len(serialized) % 8)
    tmp = dest.with_suffix(".partial")
    chunks = []
    for first, stop, out in runs:
        for off in range(first, stop, 32 << 20):
            length = min(32 << 20, stop - off)
            chunks.append(
                (8 + header_length + off, length, 8 + len(serialized) + out + off - first)
            )
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(serialized)))
        f.write(serialized)
        f.truncate(8 + len(serialized) + cursor)
        f.flush()

        def write(chunk):
            start, length, offset = chunk
            blob = fetch_range(start, start + length - 1)
            if os.pwrite(f.fileno(), blob, offset) != length:
                raise IOError("Incomplete staged weights write")

        with ThreadPoolExecutor(3) as pool:
            for _ in pool.map(write, chunks):
                pass
    tmp.replace(dest)
    return dest


def release_pages_after_use(layers):
    # Only release clean, file-backed tensor pages. Trainable parameters and
    # intermediate activations occupy anonymous memory and remain untouched.
    spans = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        if ".safetensors" in line:
            region = line.split()[0]
            lo, hi = (int(x, 16) for x in region.split("-"))
            spans.append((lo, hi))
    libc = ctypes.CDLL(None)
    page = mmap.PAGESIZE
    for layer in layers:
        pages = []
        for p in layer.parameters():
            if p.device.type != "cpu" or p.requires_grad:
                continue
            lo = ((p.data_ptr() + page - 1) // page) * page
            hi = ((p.data_ptr() + p.numel() * p.element_size()) // page) * page
            if hi > lo and any(a <= lo and hi <= b for a, b in spans):
                pages.append((lo, hi - lo))

        def discard(_module, *_args, entries=pages):
            for start, size in entries:
                libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(size), mmap.MADV_DONTNEED)

        layer.register_forward_hook(discard)
        layer.register_full_backward_hook(discard)


def native_component(root, part):
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_dir = root / "acestep-v15-base"
    verify_base_code(model_dir)
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    config._attn_implementation = "sdpa"
    class_name = "AceStepConditionEncoder" if part == "encoder" else "AceStepDiTModel"
    cls = get_class_from_dynamic_module(f"modeling_acestep_v15_base.{class_name}", str(model_dir))
    with init_empty_weights(include_buffers=False):
        module = cls(config)
    state = load_file(stage_subset(root, part))
    prefix = part + "."
    module.load_state_dict(
        {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
        assign=True,
        strict=True,
    )
    module.eval().requires_grad_(False)
    host = torch.nn.Module()
    setattr(host, part, module)
    host.config = config
    if part == "decoder":
        host.null_condition_emb = torch.nn.Parameter(
            state["null_condition_emb"], requires_grad=False
        )
        release_pages_after_use(module.layers)
    else:
        release_pages_after_use(
            list(module.lyric_encoder.layers) + list(module.timbre_encoder.layers)
        )
    return host


def write_receipt(root, key, value):
    dest = root / "cpu-phases.json"
    data = json.loads(dest.read_text()) if dest.exists() else {}
    value["peak_process_rss_linux_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data[key] = value
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(dest)


@contextmanager
def embedding_folder(assets, temporary_root):
    staged = assets / "Qwen3-Embedding-0.6B"
    if (staged / "model.safetensors").exists():
        yield staged
        return
    if temporary_root is None:
        raise FileNotFoundError("Stage the original Qwen weights or supply --temporary-text-dir")
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as name:
        folder = Path(name)
        for file in staged.iterdir():
            if file.is_file():
                (folder / file.name).symlink_to(file.resolve())
        url = f"https://huggingface.co/ACE-Music/Ace-Step1.5/resolve/{SHARED}/Qwen3-Embedding-0.6B/model.safetensors"
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "-o", str(folder / "model.safetensors"), url],
            check=True,
        )
        yield folder


def prepare(args, rows):
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from acestep.training_v2.preprocess_prompt import build_simple_prompt
    from acestep.training_v2.preprocess_vae import tiled_vae_encode
    from scipy.signal import resample_poly  # here, so --help works without SciPy

    root, work = args.assets, args.work
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    from diffusers import AutoencoderOobleck

    codec = AutoencoderOobleck.from_pretrained(root / "vae", torch_dtype=torch.bfloat16).eval()
    del codec.decoder
    gc.collect()
    for row in rows:
        raw, sr = sf.read(row["audio_path"], always_2d=True, dtype="float32")
        gcd = math.gcd(48000, sr)
        wav = torch.from_numpy(resample_poly(raw.T, 48000 // gcd, sr // gcd, axis=1).copy())
        if len(wav) == 1:
            wav = wav.expand(2, -1)
        wav = wav[:2, : round(args.max_seconds * 48000)].contiguous().unsqueeze(0)
        with torch.inference_mode():
            target = (
                tiled_vae_encode(codec, wav, torch.float32, chunk_size=61440, overlap=7680)[0]
                .bfloat16()
                .cpu()
            )
        if not torch.isfinite(target).all():
            raise ValueError("Non-finite VAE output")
        torch.save(
            {
                "target_latents": target,
                "attention_mask": torch.ones(len(target), dtype=torch.bfloat16),
            },
            work / (Path(row["audio_path"]).stem + ".pass1.pt"),
        )
    del codec
    gc.collect()
    with embedding_folder(root, args.temporary_text_dir) as text_dir:
        from transformers import AutoModel, AutoTokenizer

        if (
            digest(text_dir / "model.safetensors")
            != "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
        ):
            raise ValueError("Unexpected Qwen embedding checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
        model = AutoModel.from_pretrained(
            text_dir, dtype=torch.bfloat16, local_files_only=True
        ).eval()
        model.requires_grad_(False)
        release_pages_after_use(model.layers)
        for row in rows:
            path = work / (Path(row["audio_path"]).stem + ".pass1.pt")
            record = torch.load(path, weights_only=True)
            prompt = build_simple_prompt(row, tag_position="prepend", use_genre=False)
            with torch.inference_mode():
                text, tm = encode_text(model, tokenizer, prompt, "cpu", torch.bfloat16)
                lyric, lm = encode_lyrics(model, tokenizer, row["lyrics"], "cpu", torch.bfloat16)
            if not torch.isfinite(text).all() or not torch.isfinite(lyric).all():
                raise ValueError("Non-finite native text conditioning")
            if row.get("bpm") and f"- bpm: {row['bpm']}\n" not in prompt:
                raise ValueError("Native prompt omitted the declared tempo")
            row["native_text_prompt"] = prompt
            row["lyric_token_count"] = int(lm.sum())
            record.update(
                text_hidden_states=text,
                text_attention_mask=tm,
                lyric_hidden_states=lyric,
                lyric_attention_mask=lm,
                metadata=row,
            )
            torch.save(record, path)
            if row["split"] == "valid" and args.counterfactual_bpm:
                if not row.get("bpm") or row["bpm"] == args.counterfactual_bpm:
                    raise ValueError("Counterfactual BPM must differ from the observed tempo")
                alternate = dict(row, bpm=args.counterfactual_bpm)
                alt_prompt = build_simple_prompt(alternate, tag_position="prepend", use_genre=False)
                alternate["native_text_prompt"] = alt_prompt
                with torch.inference_mode():
                    alt_hs, alt_mask = encode_text(
                        model, tokenizer, alt_prompt, "cpu", torch.bfloat16
                    )
                if torch.equal(alt_hs, text):
                    raise ValueError("Changing BPM left the frozen Qwen representation identical")
                counterfactual = dict(
                    record,
                    text_hidden_states=alt_hs,
                    text_attention_mask=alt_mask,
                    metadata=alternate,
                )
                torch.save(
                    counterfactual, work / (Path(row["audio_path"]).stem + ".tempo.pass1.pt")
                )
    write_receipt(
        work,
        "native_vae_qwen",
        {
            "seconds": time.perf_counter() - start,
            "model_revision": SHARED,
            "recordings": len(rows),
            "qwen_model_sha256": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
            "vae_model_sha256": digest(root / "vae/diffusion_pytorch_model.safetensors"),
            "vae_dtype": "bf16",
            "vae_max_chunk_samples": 61440,
            "vae_overlap_samples": 7680,
            "text_dtype": "bf16",
            "pcm_loader": "soundfile, scipy polyphase, mono-to-stereo, 48 kHz",
        },
    )


def condition(args, rows):
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training_v2.model_loader import load_silence_latent

    start = time.perf_counter()
    encoder = native_component(args.assets, "encoder")
    silence = load_silence_latent(args.assets, "cpu", "bf16", variant="base")
    if silence.ndim == 2:
        silence = silence[None]
    names = [Path(r["audio_path"]).stem for r in rows]
    names += [n + ".tempo" for n in names if (args.work / (n + ".tempo.pass1.pt")).exists()]
    for name in names:
        record = torch.load(args.work / (name + ".pass1.pt"), weights_only=True)
        with torch.inference_mode():
            hs, mask = run_encoder(
                encoder,
                **{
                    k: record[k]
                    for k in [
                        "text_hidden_states",
                        "text_attention_mask",
                        "lyric_hidden_states",
                        "lyric_attention_mask",
                    ]
                },
                device="cpu",
                dtype=torch.bfloat16,
            )
            context = build_context_latents(
                silence, len(record["target_latents"]), "cpu", torch.bfloat16
            )
        final = {k: record[k] for k in ("target_latents", "attention_mask", "metadata")}
        final.update(
            encoder_hidden_states=hs[0], encoder_attention_mask=mask[0], context_latents=context[0]
        )
        if any(not torch.isfinite(final[k]).all() for k in FIELDS):
            raise ValueError("Non-finite native Base conditions")
        torch.save(final, args.work / (name + ".pt"))
    write_receipt(
        args.work,
        "native_base_conditions",
        {
            "seconds": time.perf_counter() - start,
            "source_revision": CODE,
            "model_revision": BASE,
            "recordings": len(rows),
            "checkpoint_bytes": (args.assets / "encoder.safetensors").stat().st_size,
            "subset_sha256": digest(args.assets / "encoder.safetensors"),
        },
    )


def train(args, rows):
    from media_acoustic_qualification_base import qualify

    args.output = args.work.parent / "trained"
    qualify(
        args,
        args.assets,
        prepared=args.work,
        decoder_loader=lambda: native_component(args.assets, "decoder"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("prepare", "condition", "train", "stage-light", "stage-encoder", "stage-decoder"),
    )
    for flag in ("source", "assets", "work", "manifest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=2.56)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--sample-steps", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--counterfactual-bpm", type=int)
    parser.add_argument("--temporary-text-dir", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    rows = labeled_files(args.manifest)
    if args.phase == "stage-light":
        stage_conditioning_assets(args.assets)
    elif args.phase.startswith("stage-"):
        stage_subset(args.assets, args.phase.split("-")[1])
    elif args.phase == "prepare":
        prepare(args, rows)
    elif args.phase == "condition":
        condition(args, rows)
    else:
        train(args, rows)


if __name__ == "__main__":
    main()
