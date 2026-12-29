"""What train infers from the data without loading a model: rows and length; and the data's
own refusals, which come before the device's (``before_the_device``).

Length is estimated from characters (about 4 per token for English text),
so no tokenizer is downloaded before the confirm screen. It is labelled an
estimate wherever it is shown.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shlex
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Sequence

from poros.core.dataset_spec import folder_files
from poros.core.env import under_agent
from poros.core.errors import PorosDataError
from poros.core.refusal import Refusal
from poros.data import AGENT_CAP, decoded, lines
from poros.preflight import data as preflight_data  # the row rules: MAX_ROWS, CHARS_PER_TOKEN

if TYPE_CHECKING:
    from poros.cli.action import Draft
    from poros.cli.context import Context

SUFFIXES = (".jsonl", ".json", ".csv")
PLAIN_NAME = re.compile(r"[\w .-]{1,64}")  # a file's name fit to repeat: it is outside text
MAX_JSON_BYTES = 256 * 2**20  # a .json is parsed whole; past this, rows stay unknown


@dataclass
class Scan:
    rows: Optional[int]  # None: not countable here (a Hub dataset)
    seq_len: Optional[int]  # the 95th-percentile row, as a power of two in [256, 4096]
    p95_tokens: Optional[int] = None  # the same row, in tokens: what a Mac's table is read by
    chars: Sequence[int] = ()  # every row's length (``_weight``: characters, ASCII's), sorted
    sides: Sequence[int] = ()  # the same for what one sequence of it holds (``_sizes``), sorted

    def kept(self, seq: int) -> float:
        """The share of rows that fit in ``seq`` tokens."""
        return bisect_right(self.chars, seq * preflight_data.CHARS_PER_TOKEN) / len(self.chars)

    @property
    def longest_tokens(self) -> Optional[int]:
        """The longest row, in tokens (the same estimate as ``p95_tokens``); None with no rows."""
        return max(1, self.chars[-1] // preflight_data.CHARS_PER_TOKEN) if self.chars else None

    @property
    def longest_rows(self) -> Optional[tuple]:
        """The longest rows, in tokens (as ``longest_tokens``; a pair's: its longer side), longest
        first: as many as an update may take (gradient_accumulation_steps' ceiling)."""
        rows = self.sides[-1024:]
        return tuple(max(1, n // preflight_data.CHARS_PER_TOKEN) for n in reversed(rows)) or None

    @property
    def whole_len(self) -> Optional[int]:
        """The length every row fits whole, as ``seq_len`` rounds it: what a run that cuts no row
        reaches (a config with no max_seq_length set)."""
        return length_for(self.longest_tokens) if self.chars else None


def length_for(tokens: int) -> int:
    """A row of ``tokens`` as the length Poros trains it at: a power of two in [256, 4096]."""
    return min(4096, max(256, 2 ** math.ceil(math.log2(max(1, tokens)))))


def local_files(cwd: Path) -> list[str]:
    """Data files in ``cwd``, newest first."""
    files = [p for p in cwd.iterdir() if p.is_file() and not p.name.startswith(".")
             and p.suffix.lower() in SUFFIXES]
    return [p.name for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)]


def _weight(text: str) -> int:
    """A string's length as the token estimate reads it (CHARS_PER_TOKEN characters a token):
    its ASCII characters, and each other character as a whole token's worth. Chinese, Japanese,
    Korean, Arabic, emoji and the like run near a token a character (or more), not four to one,
    and a length read at four would pass a fit check the run then fails."""
    plain = len(text.encode("ascii", "ignore"))
    return plain + (len(text) - plain) * preflight_data.CHARS_PER_TOKEN


def _text(row) -> int:
    """The text in one row, as ``_weight`` counts it: every string value, nested included."""
    if isinstance(row, str):
        return _weight(row)
    if isinstance(row, dict):
        return sum(_text(v) for v in row.values())
    if isinstance(row, list):
        return sum(_text(v) for v in row)
    return 0


def _sizes(row) -> tuple[int, int]:
    """A row's ``_text``, and that of the longest sequence it trains: all of it, but a pair's two
    answers, each after the prompt, are two sequences."""
    whole, pair = _text(row), isinstance(row, dict) and {"chosen", "rejected"} <= set(row)
    return whole, whole - (min(_text(row["chosen"]), _text(row["rejected"])) if pair else 0)


def _rows(path: Path) -> Iterator[tuple[int, int]]:
    """Each row's ``_sizes``."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for line in lines(f):
                if line.strip():
                    try:
                        yield _sizes(json.loads(line))
                    except ValueError:
                        yield (_weight(line),) * 2
    elif suffix == ".json":
        cap = AGENT_CAP if under_agent() else MAX_JSON_BYTES
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            if os.fstat(f.fileno()).st_size > cap:
                raise ValueError("too large to count here")  # rows unknown, not guessed
            text = f.read()
        try:
            data = json.loads(text)
        except ValueError:  # JSON Lines saved as .json
            for line in text.splitlines():
                if line.strip():
                    yield _sizes(json.loads(line))
            return
        if isinstance(data, dict):
            data = data.get("data", [data])
        if not isinstance(data, list):
            raise ValueError("not a list of rows")
        for row in data:
            yield _sizes(row)
    elif suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            for row in csv.DictReader(lines(f)):  # the header names the columns: not a row
                yield sum(_weight(str(cell or "")) for cell in row.values()), _sizes(row)[1]
    elif suffix == ".txt":  # the engine's loop: each line a row
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for line in lines(f):
                if line.strip():
                    yield (_weight(line),) * 2
    else:
        raise ValueError("not counted here")


def _parquet_rows(path: Path) -> int:
    """The rows a .parquet holds, by its footer (what is in them is the trainer's to read). Raises
    OSError or ValueError for a file that is cut or no .parquet."""
    from pyarrow import parquet

    return parquet.read_metadata(path).num_rows


#: How many rows poros train tokenizes, at most, to prove a length: the first that reaches it
#: ends the read.
MOST_TOKENIZED = 256


def proven_length(data: str, cwd: Path, tokenizer, length: int, loop: Optional[str],
                  train_on: str = "answers") -> bool:
    """Whether a row of the data, rendered and cut as the run's own builder renders and cuts it,
    fills ``length`` tokens and is kept: the classic loop's (poros.train.datasets.format_example,
    then the tokenizer's truncation at ``length``); a recipe's (poros.data.chat_item,
    pair_items, text_item: a chat whose answer the cut removes is dropped, as training drops
    it). Read as a stream under one budget for the whole source (preflight_data.MAX_ROWS rows;
    MOST_TOKENIZED of them tokenized, only rows whose UTF-8 bytes reach ``length``, since a token
    is at least a byte), stopping at the first row that proves it, over every file a folder
    gives the run. False with no evidence: a loop file's builder is its own, so it proves
    nothing. Held-out rows are the caller's to rule out (poros.cli.commands.train._proven): a
    witness must be a row the run trains on."""
    from poros import data as pdata
    from poros.recipes import PAIRS

    if loop is None or (loop != "classic" and loop not in ("sft", *PAIRS)):
        return False
    path = Path(data).expanduser()
    path = path if path.is_absolute() else cwd / path
    # the files training reads: a folder's, as the run expands it (folder_files), else the file
    files = _in_folder(path) if path.is_dir() else [path] if path.is_file() else []
    if not files:
        return False
    try:
        shape = pdata.detect(files[0]) if loop != "classic" else None
    except (OSError, ValueError):
        return False
    read = tokenized = 0  # one budget for every file of the source
    try:
        for f in files:
            for n, row in pdata._rows(f):
                read += 1
                if read > preflight_data.MAX_ROWS or tokenized >= MOST_TOKENIZED:
                    return False
                if len(json.dumps(row, ensure_ascii=False).encode("utf-8")) < length:
                    continue  # every trained token is at least a byte of the row
                tokenized += 1
                try:
                    if _fills(pdata, tokenizer, row, n, length, loop, shape, train_on):
                        return True
                except (ValueError, KeyError, TypeError):  # a row the builder refuses
                    continue
    except (OSError, ValueError, csv.Error):
        return False
    return False


def _fills(pdata, tokenizer, row, n: int, length: int, loop: str, shape: Optional[str],
           train_on: str) -> bool:
    """Whether ``row`` is kept by the run's builder with ``length`` tokens in a pass."""
    if loop == "classic":
        from poros.train.datasets import format_example

        if not any(k in row for k in ("messages", "conversations", "conversation",
                                      "instruction", "text", "content")):
            return False  # the classic loop's fallback (every string): no evidence
        ids = tokenizer(format_example(row, tokenizer), truncation=True,
                        max_length=length)["input_ids"]
        return len(ids) >= length
    if shape == "pairs":
        both = pdata.pair_items(tokenizer, row, n, length=length)
        return both is not None and max(len(d.tokens) for d in both) >= length
    if shape == "chats":
        item = pdata.chat_item(tokenizer, row, n, train_on=train_on, length=length)
        return item is not None and len(item.tokens) >= length
    item = pdata.text_item(tokenizer, row, n, length=length)
    return len(item.tokens) >= length


def _in_folder(folder: Path) -> list[Path]:
    """The files of a folder a run would read, that can be counted here; none if it reads none."""
    try:
        return [p for p in map(Path, folder_files(folder)[1]) if p.suffix.lower() in SUFFIXES]
    except (OSError, PorosDataError):
        return []


def scan(data: str, cwd: Path) -> Scan:
    if data == "synthetic":
        return Scan(rows=None, seq_len=None)
    path = Path(data).expanduser()
    path = path if path.is_absolute() else cwd / path
    files = _in_folder(path) if path.is_dir() else [path] if path.is_file() else []
    if not files:
        return Scan(rows=None, seq_len=None)  # a Hub dataset: nothing to read here
    lengths: list[int] = []
    sides: list[int] = []
    try:
        if path.suffix.lower() == ".parquet":
            return Scan(rows=_parquet_rows(path), seq_len=None)
        for f in files:
            for n, side in _rows(f):
                lengths.append(n)
                sides.append(side)
                if len(lengths) >= preflight_data.MAX_ROWS:
                    break
    except (OSError, ValueError, csv.Error):  # unreadable: rows unknown, never a partial count
        return Scan(rows=None, seq_len=None)
    if not lengths:
        return Scan(rows=0, seq_len=None)
    lengths.sort()
    p95 = lengths[min(len(lengths) - 1, math.ceil(0.95 * len(lengths)) - 1)]
    tokens = max(1, p95 // preflight_data.CHARS_PER_TOKEN)
    return Scan(rows=len(lengths), seq_len=length_for(tokens), p95_tokens=tokens, chars=lengths,
                sides=sorted(sides))


def before_the_device(draft: "Draft", ctx: "Context") -> bool:
    """The data's own refusals, said before the device's (docs/training.md's order: the output
    folder, the data, then the GPU): a file with no rows, or rows a run would stop at. The
    output folder was checked as the words resolved. False where the question on the table is a
    data file that was not found: that is the data's refusal, and comes first too."""
    a = draft.action
    if a is None:
        asked = draft.questions[0] if draft.questions else None
        return not (asked is not None and asked.id == "data" and asked.default is None)
    if Path(a.data).is_file():
        if scan(a.data, ctx.cwd).rows == 0:
            raise Refusal("E_DATASET", "No rows", f"{a.data} has no rows to train on")
        refuse_stops(a.data)
    return True


def refuse_stops(path: str) -> None:
    """A row a run would fail at, or train on nothing at, refused now: in the queue it fails only
    when its turn comes. The first 200,000 rows are read, as `data` reads them."""
    from poros.cli.verbs import data as data_verb
    from poros.preflight import data as preflight_data

    if Path(path).suffix.lower() == ".parquet":  # the trainer's to read, but for tool calls
        from pyarrow import parquet

        try:
            file = parquet.ParquetFile(path)
            chats = [c.name for c in file.schema_arrow if c.name in (
                "messages", "conversations", "conversation")
                and re.search("tool_calls|json", str(c.type))]  # json: as datasets writes a chat
            batches = file.iter_batches(1000, columns=chats) if chats else ()
            for n, row in enumerate((row for b in batches for row in b.to_pylist()), 1):
                turns = [decoded(t) for c in chats for t in decoded(row[c]) or ()]
                if any(isinstance(t, dict) and decoded(t.get("tool_calls")) for t in turns):
                    raise Refusal("E_DATASET", "Rows that stop a run", f"row {n} has tool_calls, "
                                  "which do not train yet: write each call into its message's "
                                  "content")
        except (OSError, ValueError):
            raise Refusal("E_DATASET", "Can't read it",
                          f"{Path(path).name} is cut short, or is not a .parquet file") from None
        return
    stops = preflight_data.stops(Path(path))
    if stops:
        more = f"; and {len(stops) - 3} more" if len(stops) > 3 else ""
        plain = data_verb._PLAIN_PATH.fullmatch(path)  # a name fit to repeat, or none
        raise Refusal("E_DATASET", "Rows that stop a run", "; ".join(stops[:3]) + more,
                      context=["`poros data <file> --fix` writes a clean copy beside your "
                               "file: it leaves out the rows a run cannot train on, turns the "
                               "rest into one shape, and never changes your file"],
                      fix=shlex.join(["poros", "data", path, "--fix"]) if plain else "",
                      note="writes a clean copy, and the train command for it")


def same_shape(held: Optional[str], shape: Optional[str]) -> None:
    """An --eval file holds rows of the training data's shape: chats for chats, pairs for pairs.
    Refused now, not when the run reaches its first score."""
    from poros import data as pdata

    if not held or shape is None:
        return
    try:
        said = pdata.detect(Path(held))
    except ValueError as exc:
        raise Refusal("E_DATASET", "Can't read the eval file", str(exc)) from None
    if said != shape:
        raise Refusal("E_USAGE", "Not the data's shape",
                      f"{Path(held).name} holds {said}, and the data holds {shape}",
                      context=["--eval takes held-out rows of the data's shape"])
