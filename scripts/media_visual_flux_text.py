"""Prepare exact FLUX.2 Klein conditioning on CPU with one Qwen3 layer in memory."""

import argparse
import concurrent.futures as futures
import hashlib
import inspect
import json
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

import torch
from accelerate import init_empty_weights
from media_visual_pretrained_slice import range_bytes
from media_visual_qualification import CHECKPOINTS, atomic_json, finite
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3Config
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding


def layer_state(keys, entries, args):
    groups, layout = [], []
    offset = 0
    for key in sorted(keys, key=lambda x: (entries[x][0], entries[x][1])):
        url, start, end, shape = entries[key]
        if groups and groups[-1][0] == url and groups[-1][2] == start:
            groups[-1][2] = end
        else:
            groups.append([url, start, end, offset])
        layout.append((key, offset, end - start, shape))
        offset += end - start
    parts = [
        (url, p, min(p + 8 * 1024**2, stop), pos + p - start)
        for url, start, stop, pos in groups
        for p in range(start, stop, 8 * 1024**2)
    ]
    with tempfile.NamedTemporaryFile(dir=args.scratch, prefix="poros-qwen3-text-") as f:
        f.truncate(offset)

        def download(part):
            url, start, end, pos = part
            data = range_bytes(url, start, end)
            if os.pwrite(f.fileno(), data, pos) != len(data):
                raise OSError("Incomplete weight write")

        with futures.ThreadPoolExecutor(args.workers) as pool:
            for _ in pool.map(download, parts):
                pass
        mapped = torch.from_file(f.name, size=offset, dtype=torch.uint8)
    return {
        k: mapped[pos : pos + n].view(torch.bfloat16).reshape(shape) for k, pos, n, shape in layout
    }


def main(args):
    repo, rev = CHECKPOINTS["flux"]
    root = f"https://huggingface.co/{repo}/resolve/{rev}/text_encoder/"

    def read_json(filename):
        with urllib.request.urlopen(root + filename, timeout=60) as r:
            return json.load(r)

    config = Qwen3Config.from_dict(read_json("config.json"))
    config._attn_implementation = "sdpa"
    if any(t != "full_attention" for t in config.layer_types[:27]):
        raise ValueError("The published 4B text encoder is expected to use full causal attention")
    tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer", revision=rev)
    captions = {"", *args.prompt}
    for split in ("train", "val", "test"):
        for line in (args.fixture / f"image-{split}.jsonl").read_text().splitlines():
            captions.add(json.loads(line)["caption"])
    captions = sorted(captions)
    index = read_json("model.safetensors.index.json")["weight_map"]
    entries = {}
    for filename in sorted(set(index.values())):
        url = root + filename
        raw = range_bytes(url, 0, 262144)
        size = struct.unpack("<Q", raw[:8])[0]
        if size > len(raw) - 8:
            raw = range_bytes(url, 0, size + 8)
        for key, item in json.loads(raw[8 : 8 + size]).items():
            if key == "__metadata__":
                continue
            if item["dtype"] != "BF16":
                raise ValueError(f"Unexpected published dtype {key}: {item['dtype']}")
            start, end = item["data_offsets"]
            entries[key] = (url, 8 + size + start, 8 + size + end, item["shape"])
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in captions
    ]
    batch = tokenizer(
        prompts, padding="max_length", truncation=True, max_length=args.tokens, return_tensors="pt"
    )
    source = {
        "repo": repo,
        "revision": rev,
        "captions": captions,
        "tokens": args.tokens,
        "layers": [9, 18, 27],
        "dtype": "bfloat16",
        "input_ids": batch["input_ids"].tolist(),
    }
    fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    resume = args.output / (fingerprint + ".partial.safetensors")
    archive = load_file(str(resume)) if resume.exists() else {}
    layer = int(archive.pop("next").item()) if archive else 0
    if layer:
        hidden = archive.pop("hidden")
    else:
        url, begin, _, shape = entries["model.embed_tokens.weight"]
        stride = shape[-1] * 2
        unique, reverse = batch["input_ids"].unique(return_inverse=True)

        def lookup(token):
            pos = begin + int(token) * stride
            return torch.frombuffer(
                bytearray(range_bytes(url, pos, pos + stride)), dtype=torch.bfloat16
            )

        with futures.ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lookup, unique.tolist()))
        hidden = torch.stack(rows)[reverse].reshape(*batch["input_ids"].shape, shape[-1])
    pos = torch.arange(hidden.shape[1], dtype=torch.long)[None]
    mask_args = dict(
        config=config,
        attention_mask=batch["attention_mask"],
        past_key_values=None,
        position_ids=pos,
    )
    if "cache_position" in inspect.signature(create_causal_mask).parameters:
        mask_args.update(cache_position=pos[0], input_embeds=hidden)
    else:
        mask_args["inputs_embeds"] = hidden
    mask = create_causal_mask(**mask_args)
    rope = Qwen3RotaryEmbedding(config)(hidden, pos)
    with torch.no_grad():
        for i in range(layer, 27):
            prefix = f"model.layers.{i}."
            keys = [k for k in entries if k.startswith(prefix)]
            weights = layer_state(keys, entries, args)
            with init_empty_weights(include_buffers=False):
                unit = Qwen3DecoderLayer(config, i)
            unit.load_state_dict(
                {k[len(prefix) :]: v for k, v in weights.items()}, assign=True, strict=True
            )
            finite(hidden, "Qwen3 layer input")
            hidden = unit.eval()(
                hidden,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=rope,
                use_cache=False,
            )
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if i + 1 in (9, 18, 27):
                archive[str(i + 1)] = hidden.detach().contiguous()
            del unit, weights
            temp = resume.with_suffix(".tmp")
            # The latest layer may also be one of the three output taps.
            save_file(
                {**archive, "hidden": hidden.clone().contiguous(), "next": torch.tensor(i + 1)},
                str(temp),
            )
            temp.replace(resume)
            print(f"Encoded native Qwen3 layer {i + 1}/27", flush=True)
    embeds = torch.stack([archive[str(i)] for i in (9, 18, 27)], dim=1).permute(0, 2, 1, 3)
    embeds = finite(embeds.reshape(len(captions), args.tokens, -1), "FLUX.2 conditioning")
    for i, caption in enumerate(captions):
        path = args.output / (hashlib.sha256(caption.encode()).hexdigest() + ".safetensors")
        save_file({"text": embeds[i : i + 1].contiguous()}, str(path))
    atomic_json(args.output / "text.json", source)
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)  # what prepare encodes
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Additional held-out generation prompt; repeat for more than one",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    args.scratch.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    main(args)
