#!/usr/bin/env python3
"""Release helper for Poros. Versions are MAJOR.MINOR.PATCH, or .N after it for a fix to that
release, and a release's tag is v<version>.

  python scripts/release.py version                         print the version, or fail if the
                                                            files that hold it disagree
  python scripts/release.py bump patch|minor|major          write the next version to each file
  python scripts/release.py check-signers [FILE]            fail unless FILE holds real signing keys
  python scripts/release.py check-unpublished NAME VERSION  fail if PyPI already has it
  python scripts/release.py verify-dist DIR --expected VERSION [--name NAME]
  python scripts/release.py check-pending                   fail while a value the release needs
                                                            from a run is pending or missing in
                                                            the tree (the tree alone)

pyproject.toml is the version the build uses. poros/__init__.py and CITATION.cff carry the same
number, and `version` refuses while any of the three differs. Standard library only, so it runs
anywhere build.sh does.
"""

from __future__ import annotations

import argparse
import email.parser
import json
import re
import sys
import tarfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
INIT = ROOT / "poros" / "__init__.py"
CITATION = ROOT / "CITATION.cff"
SIGNERS = ROOT / ".github" / "allowed_signers"
# What a release may not ship while pending: the values a run on the release commit has still to
# give (each named with its run), and any catalog field still marked PENDING.
PENDING_LIST = ROOT / "tests" / "data" / "pending_values.json"
CATALOG = ROOT / "poros" / "catalog.toml"
CELLS = ROOT / "poros" / "plan" / "cells.json"
SHAPES = ROOT / "poros" / "plan" / "shapes.json"
PENDING = "PENDING"

SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(\.[1-9]\d*)?$")
# The line in each file that holds the version, written back by `bump`.
LINES = {
    PYPROJECT: re.compile(r'^version = "(?P<v>[^"]+)"$', re.MULTILINE),
    INIT: re.compile(r'^__version__ = "(?P<v>[^"]+)"$', re.MULTILINE),
    CITATION: re.compile(r"^version: (?P<v>\S+)$", re.MULTILINE),
}
# One allowed_signers line: principal, namespaces="git", key type, base64 key, optional comment.
SIGNER = re.compile(
    r'^\S+@\S+ namespaces="git" '
    r"(ssh-ed25519|sk-ssh-ed25519@openssh\.com|ecdsa-sha2-nistp256|sk-ecdsa-sha2-nistp256@openssh\.com)"
    r" AAAA[0-9A-Za-z+/]+={0,3}( \S.*)?$"
)

# Nothing that looks like a credential ships in a public package.
FORBIDDEN = re.compile(
    r"(^|/)(\.env(\.[^/]*)?|[^/]*\.pem|[^/]*\.key|id_(rsa|ecdsa|ed25519)(_sk)?|\.netrc|\.pypirc|\.git)(/|$)"
)


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def _found(path: Path) -> str:
    rel = path.relative_to(ROOT)
    if not path.is_file():
        fail(f"{rel} not found")
    m = LINES[path].search(path.read_text(encoding="utf-8"))
    if not m:
        fail(f"no version line in {rel}")
    return m["v"]


def current_version() -> str:
    """The version, once pyproject.toml, poros/__init__.py and CITATION.cff agree on it."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8")).get("project", {})
    version = project.get("version")
    if not isinstance(version, str) or version != _found(PYPROJECT):
        fail("pyproject.toml's [project] version is not on its own `version = \"...\"` line")
    found = {p.relative_to(ROOT).as_posix(): _found(p) for p in LINES}
    if len(set(found.values())) != 1:
        fail("the version differs between files: "
             + ", ".join(f"{k} {v}" for k, v in found.items()))
    if not SEMVER.match(version):
        fail(f"{version} is not MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH.N")
    return version


def next_version(current: str, part: str) -> str:
    major, minor, patch = (int(x) for x in current.split(".")[:3])
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def cmd_bump(args: argparse.Namespace) -> None:
    old = current_version()
    new = next_version(old, args.part)
    for path, line in LINES.items():
        text = path.read_text(encoding="utf-8")
        m = line.search(text)
        path.write_text(text[: m.start("v")] + new + text[m.end("v"):], encoding="utf-8")
    print(f"{old} -> {new}")
    print(f"Add a `## [{new}]` section to CHANGELOG.md in the same PR.")


def cmd_version(_: argparse.Namespace) -> None:
    print(current_version())


def signer_problems(text: str) -> list[str]:
    """Why an allowed_signers file can't verify a release tag; empty when it can."""
    lines = [s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if not lines:
        return ["it holds no key"]
    problems = []
    for n, line in enumerate(lines, 1):
        if "EDIT" in line:
            problems.append(f"key line {n} is still the placeholder")
        elif not SIGNER.match(line):
            problems.append(f'key line {n} is not `<email> namespaces="git" <key type> <key>`')
    return problems


def cmd_check_signers(args: argparse.Namespace) -> None:
    path = Path(args.file)
    if not path.is_file():
        fail(f"{path} not found")
    problems = signer_problems(path.read_text(encoding="utf-8"))
    if problems:
        fail(f"{path} can't verify a release tag: " + "; ".join(problems)
             + ". Paste the release key's public line in first.")
    print(f"ok: {path} holds a signing key")


def cmd_check_unpublished(args: argparse.Namespace) -> None:
    url = f"https://pypi.org/pypi/{args.name}/{args.version}/json"
    try:
        with urllib.request.urlopen(url, timeout=15):
            fail(f"{args.name} {args.version} is already on PyPI. Bump first: "
                 "python scripts/release.py bump patch")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            print(f"warning: PyPI answered {e.code}; could not confirm {args.version} is new",
                  file=sys.stderr)
    except OSError as e:
        print(f"warning: could not reach PyPI ({e}); PyPI will still refuse a duplicate",
              file=sys.stderr)


def _metadata(raw: bytes) -> email.message.Message:
    return email.parser.BytesParser().parsebytes(raw)


def cmd_verify_dist(args: argparse.Namespace) -> None:
    dist = Path(args.dir)
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        fail(f"expected one wheel and one sdist in {dist}, found {len(wheels)} and {len(sdists)}")
    wheel, sdist = wheels[0], sdists[0]

    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(meta) != 1:
            fail(f"{wheel.name} has {len(meta)} METADATA files")
        wheel_meta = _metadata(z.read(meta[0]))
    with tarfile.open(sdist) as t:
        snames = t.getnames()
        pkg_info = [n for n in snames if n.count("/") == 1 and n.endswith("/PKG-INFO")]
        if len(pkg_info) != 1:
            fail(f"{sdist.name} has no top-level PKG-INFO")
        sdist_meta = _metadata(t.extractfile(pkg_info[0]).read())

    for label, meta in (("wheel", wheel_meta), ("sdist", sdist_meta)):
        if meta["Version"] != args.expected:
            fail(f"{label} version is {meta['Version']}, expected {args.expected}")
        if args.name and meta["Name"] != args.name:
            fail(f"{label} name is {meta['Name']}, expected {args.name}")

    leaked = [n for n in names + snames if FORBIDDEN.search(n)]
    if leaked:
        fail("files that look like credentials are in the package:\n  " + "\n  ".join(leaked))

    size = sum(p.stat().st_size for p in (wheel, sdist)) / 1e6
    print(f"ok: {wheel.name} + {sdist.name} at {args.expected}, {len(names)} files in the "
          f"wheel, {size:.1f} MB")


def _pending_fields(value: object, where: str) -> list[str]:
    """Every field under ``value`` (a table, its rows and tables, a list) that says PENDING."""
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _pending_fields(v, f"{where} {k}")]
    if isinstance(value, list):
        return [x for i, v in enumerate(value) for x in _pending_fields(v, f"{where}[{i}]")]
    return [where] if value == PENDING else []


# The plan's cell key as poros/plan/receipts.py reads it for a match (Request's fields and the GPU):
# these it reads as given (a cell without one fails the plain run's match: receipts._key_value), and
# these with the value it takes where the key leaves them out. tests/test_catalog.py holds the two
# lists to poros.plan.receipts.Request.
_KEY_GIVEN = ("model", "quantization", "seq_len", "block_size", "batch", "grad_accum", "lora_rank",
              "lora_dropout", "load_strategy", "selfcheck", "entry", "gpu",
              "loss", "head")  # read with a default that depends on the key: given in the cell
_KEY_DEFAULT = {"path": "sequential", "moe_compute": "reference", "fused_compute": False,
                "offload": False, "host_inputs": False, "expert_cache": None, "dequant_cache": None,
                "attention": "math", "pair": False, "looped_attention": None, "state": "device"}
_MISSING = object()


def _key_value(key: dict, name: str) -> object:
    """A cell key's field as the plan's match reads it (receipts._key_value)."""
    if name in _KEY_DEFAULT:
        value = key.get(name, _KEY_DEFAULT[name])
        return bool(value) if name in ("offload", "host_inputs") else value
    return key.get(name, _MISSING)


def cell_key_problems(key: dict, want: dict, null: list) -> list[str]:
    """Why a cell's key is not the default request's: every field the match reads given or
    defaulted, those in ``want`` equal, those in ``null`` empty (TOML has no null)."""
    out = [f"{n} missing" for n in _KEY_GIVEN if n not in key]
    out += [f"{n} {_key_value(key, n)!r}, not {v!r}" for n, v in want.items()
            if _key_value(key, n) != v]
    out += [f"{n} {_key_value(key, n)!r}, not null" for n in null
            if _key_value(key, n) is not None]
    return out


def _numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def tree_problems() -> list[str]:
    """What the tagged tree itself says is still missing, read from the tree alone and failing
    closed (no other repository, no benchmark log): poros/catalog.toml missing; the literal
    PENDING at any depth in poros/catalog.toml (its [[model.metal]] rows and [model.requires]
    tables included), poros/plan/cells.json, poros/plan/shapes.json, and in
    tests/data/pending_values.json's list where that file exists; and for each catalog model with
    a [model.requires] table: its cell in poros/plan/cells.json at the full key ``cell`` names,
    with every field ``cell_fields`` names present and numeric, and its shape signature in
    poros/plan/shapes.json, populated (with the loop's fields where ``shape = "looped"``).
    Nothing else: whether the values are true (the receipts behind them, the gate's result, the
    commit it ran on) is checked by tests/test_catalog.py and the certification session, not
    here."""
    if not CATALOG.is_file():
        return ["poros/catalog.toml is missing"]
    found: list[str] = []
    catalog = tomllib.loads(CATALOG.read_text(encoding="utf-8"))
    for k, v in catalog.items():  # from the root: every table and field, the models by their id
        if k != "model":
            found += _pending_fields(v, f"poros/catalog.toml {k}")
    for m in catalog.get("model", []):
        found += _pending_fields(m, f"poros/catalog.toml: {m.get('id')}")
    tables = {}
    for name, path in (("poros/plan/cells.json", CELLS), ("poros/plan/shapes.json", SHAPES)):
        tables[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if tables[name] is not None:
            found += _pending_fields(tables[name], name)
    if PENDING_LIST.is_file():
        for p in json.loads(PENDING_LIST.read_text(encoding="utf-8")).get("pending", []):
            found.append(f"{p.get('table')}: {p.get('model')} {p.get('field')} "
                         f"(from {p.get('run')})")
    cells, shapes = tables["poros/plan/cells.json"], tables["poros/plan/shapes.json"]
    for m in catalog.get("model", []):
        model, needs = m.get("id"), m.get("requires") or {}
        want, null = needs.get("cell"), needs.get("cell_null", [])
        if want:
            reads = set(_KEY_GIVEN) | set(_KEY_DEFAULT)
            unknown = sorted((set(want) | set(null)) - reads)
            short = sorted(reads - set(want) - set(null))
            if unknown or short:
                found.append(f"poros/catalog.toml: {model}'s required cell names {unknown or ''} "
                             f"the match does not read, and leaves out {short or ''}")
            hits = [c for c in (cells or []) if c.get("key", {}).get("model") == model
                    and not cell_key_problems(c.get("key", {}), want, null)]
            if cells is None:
                found.append(f"poros/plan/cells.json is missing: {model} needs its cell")
            elif not hits:
                near = [cell_key_problems(c.get("key", {}), want, null) for c in cells
                        if c.get("key", {}).get("model") == model]
                found.append(f"poros/plan/cells.json: no {model} cell at the default request's "
                             f"key{f' (nearest: {near[0]})' if near else ''}")
            else:
                missing = [[n for n in needs.get("cell_fields", [])
                            if not _numeric(c.get("fields", {}).get(n, {}).get("value"))]
                           for c in hits]
                if all(missing):  # no cell at the key holds every measured field
                    found.append(f"poros/plan/cells.json: {model}'s cell has no numeric "
                                 f"{', '.join(missing[0])}")
        if needs.get("shape"):
            entry = ((shapes or {}).get("models") or {}).get(model) or {}
            signature = entry.get("signature") or {}
            loop = signature.get("loop") if isinstance(signature, dict) else None
            if not signature or not signature.get("model_type"):
                found.append(f"poros/plan/shapes.json: no shape signature for {model}")
            elif needs["shape"] == "looped" and not (
                    isinstance(loop, dict)
                    and all(_numeric(loop.get(k)) for k in ("start", "end", "passes",
                                                            "gate_rank"))):
                found.append(f"poros/plan/shapes.json: {model}'s signature has no loop fields")
    return found


def cmd_check_pending(_: argparse.Namespace) -> None:
    found = tree_problems()
    if found:
        fail("a release ships no pending value and no missing record; fill each from its run "
             "first:\n  " + "\n  ".join(found))
    print("ok: nothing pending, every record the catalog requires is in the tree")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version").set_defaults(fn=cmd_version)
    b = sub.add_parser("bump")
    b.add_argument("part", choices=["patch", "minor", "major"])
    b.set_defaults(fn=cmd_bump)
    s = sub.add_parser("check-signers")
    s.add_argument("file", nargs="?", default=str(SIGNERS))
    s.set_defaults(fn=cmd_check_signers)
    c = sub.add_parser("check-unpublished")
    c.add_argument("name")
    c.add_argument("version")
    c.set_defaults(fn=cmd_check_unpublished)
    v = sub.add_parser("verify-dist")
    v.add_argument("dir")
    v.add_argument("--expected", required=True)
    v.add_argument("--name", default="")
    v.set_defaults(fn=cmd_verify_dist)
    sub.add_parser("check-pending").set_defaults(fn=cmd_check_pending)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
