"""Read named files from pinned per-sequence archives without downloading all RGB-D frames."""

import json
import os
import pathlib
import struct
import tempfile
import time
import urllib.request
import zipfile
import zlib

REVISION = "1d5e83b2bceb68b70629509b74adc5fbe6d46b66"
BASE = "https://huggingface.co/datasets/Linpeng502502/YCB_Video_Dataset/resolve/" + REVISION
ROOT = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path("ycb-source")


def write_atomic(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        tmp.write(payload)
    try:
        os.replace(name, path)
    finally:
        pathlib.Path(name).unlink(missing_ok=True)


def read_range(seq, spec):
    url = f"{BASE}/data/{seq:04d}.zip?r={spec.replace('-', '_')}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"Range": "bytes=" + spec, "User-Agent": "Poros SKU fixture"}
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                if resp.status != 206:
                    raise ValueError(f"Server must support HTTP ranges ({resp.status})")
                lo = int(resp.headers["Content-Range"].split()[1].split("-")[0])
                data = resp.read()
                if spec[0] != "-" and lo != int(spec.split("-")[0]):
                    raise ValueError("Wrong content range received")
                return lo, data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def index(seq):
    CACHE.mkdir(parents=True, exist_ok=True)
    disk = CACHE / f"{seq:04d}-index.json"
    if disk.exists():
        return json.loads(disk.read_text())
    lo, end = read_range(seq, "-2048")
    k = end.rindex(b"PK\x05\x06")
    _, _, _, _, count, size, offset, _ = struct.unpack_from("<4s4H2LH", end, k)
    _, raw = read_range(seq, f"{offset}-{offset + size - 1}")
    entries = {}
    pos = 0
    for _ in range(count):
        row = struct.unpack_from(zipfile.structCentralDir, raw, pos)
        length = row[zipfile._CD_FILENAME_LENGTH]
        name = raw[pos + 46 : pos + 46 + length].decode()
        entries[name] = [
            row[zipfile._CD_LOCAL_HEADER_OFFSET],
            row[zipfile._CD_COMPRESSED_SIZE],
            row[zipfile._CD_CRC],
            row[zipfile._CD_COMPRESS_TYPE],
        ]
        pos += 46 + length + row[zipfile._CD_EXTRA_FIELD_LENGTH] + row[zipfile._CD_COMMENT_LENGTH]
    write_atomic(disk, json.dumps(entries).encode())
    return entries


def fetch(seq, data, name):
    if not name.startswith(f"{seq:04d}/"):
        name = f"{seq:04d}/" + name
    out = CACHE / name
    if out.exists():
        cached = out.read_bytes()
        if zlib.crc32(cached) == data[name][2]:
            return

    out.parent.mkdir(parents=True, exist_ok=True)
    offset, size, crc, typ = data[name]
    _, raw = read_range(seq, f"{offset}-{offset + size + 1023}")
    header = struct.unpack_from(zipfile.structFileHeader, raw)
    at = 30 + header[zipfile._FH_FILENAME_LENGTH] + header[zipfile._FH_EXTRA_FIELD_LENGTH]
    compressed = raw[at : at + size]
    if typ == 8:
        payload = zlib.decompress(compressed, -15)
    elif typ == 0:
        payload = compressed
    else:
        raise ValueError(typ)
    if zlib.crc32(payload) != crc:
        raise ValueError("CRC mismatch: " + name)
    write_atomic(out, payload)
