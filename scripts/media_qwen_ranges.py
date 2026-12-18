"""Read a pinned public Qwen checkpoint by tensor range, without caching entire shards."""

import hashlib
import json
import math
import os
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import requests
import torch
from safetensors import safe_open

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class CheckpointRanges:
    def __init__(self, model, revision, component, index):
        self.base = f"https://huggingface.co/{model}/resolve/{revision}/{component}/"
        self.index = json.loads(index.read_text())["weight_map"]
        self.model = model
        self.revision = revision

    @lru_cache(maxsize=16)
    def _signed_url(self, shard):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard name {shard}")
        response = requests.get(
            self.base + shard, params={"download": "true"}, allow_redirects=False, timeout=30
        )
        if not response.is_redirect:
            response.raise_for_status()
            raise ValueError(f"Missing CDN redirect for {shard}")
        return response.headers["Location"]

    def read(self, shard, start, stop, write):
        for attempt in range(4):
            try:
                with requests.get(
                    self._signed_url(shard),
                    headers={"Range": f"bytes={start}-{stop - 1}"},
                    stream=True,
                    timeout=(15, 120),
                ) as response:
                    response.raise_for_status()
                    expected = f"bytes {start}-{stop - 1}/"
                    if response.status_code != 206 or not response.headers.get(
                        "Content-Range", ""
                    ).startswith(expected):
                        raise ValueError(f"Unverified range for {shard}: {start} to {stop}")
                    cursor = 0
                    for chunk in response.iter_content(1024 * 1024):
                        if cursor + len(chunk) > stop - start:
                            raise ValueError(f"Excess data in {shard} range")
                        write(cursor, chunk)
                        cursor += len(chunk)
                    if cursor != stop - start:
                        raise OSError(f"Truncated range in {shard}")
                    return
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                self._signed_url.cache_clear()
                time.sleep(2**attempt)

    def bytes(self, shard, start, stop):
        result = bytearray(stop - start)

        def store(offset, chunk):
            result[offset : offset + len(chunk)] = chunk

        self.read(shard, start, stop, store)
        return result

    @lru_cache(maxsize=16)
    def header(self, shard):
        size = int.from_bytes(self.bytes(shard, 0, 8), "little")
        if not 0 < size <= 16 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header in {shard}")
        return size + 8, json.loads(self.bytes(shard, 8, 8 + size))

    def tensor(self, key):
        shard = self.index[key]
        payload, header = self.header(shard)
        info = header[key]
        start, stop = info["data_offsets"]
        if stop - start != math.prod(info["shape"]) * DTYPES[info["dtype"]].itemsize:
            raise ValueError(f"Invalid size for {key}")
        return shard, start + payload, stop + payload, info

    def embedding_rows(self, key, ids):
        shard, start, _, info = self.tensor(key)
        n, dim = info["shape"]
        dtype = DTYPES[info["dtype"]]
        stride = dim * dtype.itemsize
        requested = ids.unique().tolist()

        def load(i):
            if not 0 <= i < n:
                raise ValueError(f"Vocabulary row {i} is outside {key}")
            return torch.frombuffer(
                self.bytes(shard, start + i * stride, start + (i + 1) * stride), dtype=dtype
            ).half()

        with ThreadPoolExecutor(max_workers=8) as pool:
            records = dict(zip(requested, pool.map(load, requested), strict=True))
        return torch.stack([records[i] for i in ids.flatten().tolist()]).reshape(*ids.shape, dim)

    def subset(self, keys, path):
        """Atomically publish selected checkpoint bytes as an independent safetensors file."""
        entries = []
        for key in keys:
            shard, start, stop, info = self.tensor(key)
            entries.append((shard, start, stop, key, info))
        entries.sort()
        header = {"__metadata__": {"model": self.model, "revision": self.revision}}
        spans = []
        cursor = 0
        for shard, a, b, key, info in entries:
            header[key] = dict(
                dtype=info["dtype"], shape=info["shape"], data_offsets=[cursor, cursor + b - a]
            )
            if spans and spans[-1][0] == shard and spans[-1][2] == a:
                spans[-1][2] = b
            else:
                spans.append([shard, a, b, cursor])
            cursor += b - a
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "selected.safetensors"
            with staged.open("wb") as data:
                data.write(struct.pack("<Q", len(raw)) + raw)
                data.truncate(8 + len(raw) + cursor)
            work = []
            for shard, a, b, dest in spans:
                for lo in range(a, b, 64 * 1024**2):
                    work.append(
                        (shard, lo, min(lo + 64 * 1024**2, b), 8 + len(raw) + dest + lo - a)
                    )

            def copy(item):
                shard, lo, hi, dest = item
                with staged.open("rb+", buffering=0) as data:

                    def store(offset, chunk):
                        data.seek(dest + offset)
                        data.write(chunk)

                    self.read(shard, lo, hi, store)

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(copy, work))
            os.replace(staged, path)
        return path


def block_subset(source, keys, directory):
    key = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
    path = directory / f"block-{key}.safetensors"
    receipt = path.with_suffix(".sha256")
    if path.exists() and receipt.exists():
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() == receipt.read_text():
                return path
    source.subset(keys, path)
    with path.open("rb") as data:
        checksum = hashlib.file_digest(data, "sha256").hexdigest()
    receipt.write_text(checksum)
    return path


@torch.inference_mode()
def encode_bounded(root, source, tokenizer, captions, directory):
    from accelerate import init_empty_weights
    from diffusers import QwenImagePipeline
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    config = Qwen2_5_VLConfig.from_json_file(str(root / "text_encoder/config.json")).text_config
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = Qwen2_5_VLTextModel(config)
    model.eval()
    pipe = QwenImagePipeline(
        transformer=None, vae=None, text_encoder=None, tokenizer=tokenizer, scheduler=None
    )
    captions = list(dict.fromkeys(captions))
    drop = pipe.prompt_template_encode_start_idx
    # Right padding preserves unpadded text positions. Only valid hidden states enter the cache.
    previous = tokenizer.padding_side
    try:
        tokenizer.padding_side = "right"
        tokens = tokenizer(
            [pipe.prompt_template_encode.format(c) for c in captions],
            max_length=pipe.tokenizer_max_length + drop,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = previous
    z = source.embedding_rows("model.embed_tokens.weight", tokens.input_ids)
    with (
        tempfile.TemporaryDirectory(dir=directory) as tmp,
        ThreadPoolExecutor(max_workers=1) as prefetch,
    ):
        scratch = Path(tmp)
        norm = source.subset(["model.norm.weight"], scratch / "norm.safetensors")
        with safe_open(norm, framework="pt", device="cpu") as file:
            model.norm.load_state_dict(
                {"weight": file.get_tensor("model.norm.weight").half()}, assign=True
            )

        def stage(i):
            prefix = f"model.layers.{i}."
            keys = [k for k in source.index if k.startswith(prefix)]
            return source.subset(keys, scratch / f"{i}.safetensors")

        fetched = {0: prefetch.submit(stage, 0)}
        for i, layer in enumerate(model.layers):

            def load(module, inputs, i=i):
                path = fetched.pop(i).result()
                if i + 1 < len(model.layers):
                    fetched[i + 1] = prefetch.submit(stage, i + 1)
                prefix = f"model.layers.{i}."
                with safe_open(path, framework="pt", device="cpu") as file:
                    weights = {
                        k.removeprefix(prefix): file.get_tensor(k).half() for k in file.keys()
                    }
                module.load_state_dict(weights, assign=True, strict=True)
                path.unlink()

            def release(module, inputs, output):
                module.to_empty(device="meta")

            layer.register_forward_pre_hook(load)
            layer.register_forward_hook(release)
        encoded = model(
            inputs_embeds=z, attention_mask=tokens.attention_mask, use_cache=False
        ).last_hidden_state
    features = {}
    for i, caption in enumerate(captions):
        length = int(tokens.attention_mask[i].sum())
        text = encoded[i : i + 1, drop:length].contiguous()
        if text.shape[1] == 0 or not torch.isfinite(text).all():
            raise ValueError("Empty or non-finite Qwen prompt embedding")
        features[caption] = (text, torch.ones(text.shape[:2], dtype=torch.bool))
    return features
