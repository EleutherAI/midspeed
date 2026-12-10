"""Make the Bergson dataset of one scoring shard: an equal share of the training windows.

Each row is one 8,192-token window, cut the way OLMo-core cuts a token file (consecutive
windows, tail dropped). Literal <|pad|> tokens (ID 100277, present in olmocr_science_pdfs)
are masked to -100 in `labels` so Bergson does not train or score on padding. Windows whose
target positions are all <|pad|> are omitted from the Bergson dataset (avoiding 0/0 NaN
under loss_reduction: mean) and recorded in `zero_windows.json`, where `midspeed filter`
gives them score 0.0.

With SPLIT=windows, the windows of the pool, in the order of the sorted file paths, are cut
into N_SHARDS consecutive ranges of the same size, so that every shard takes the same time.
A range can start and end inside a file. With SPLIT=files (the default), a shard is every
N-th file. index.json lists the scored window ranges in row order, so that `midspeed filter`
can map each score to its window. Bergson needs a row count that the 4 GPUs divide, so the
last scored window is repeated up to 3 times at the end.

With PART and N_PARTS, the dataset holds only one of N_PARTS equal ranges of the windows of
the shard.

Run: python -I prep_shard.py POOL_DIR SHARD N_SHARDS OUT_DIR [SPLIT [PART N_PARTS]]
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

WINDOW = 8192
PAD = 100277  # <|pad|> in allenai/Olmo-3-1025-7B
GPUS = 4


def _shard_index(counts: list[tuple[str, int]], shard: int, n_shards: int, split: str) -> list[dict]:
    """The part of each file that falls in the shard: path, first window and window count."""
    if split == "files":
        return [{"path": path, "start": 0, "windows": n} for path, n in counts[shard::n_shards] if n]
    if split != "windows":
        raise ValueError(f"SPLIT must be files or windows, not {split!r}")
    return _equal_range([{"path": path, "start": 0, "windows": n} for path, n in counts], shard, n_shards)


def _equal_range(entries: list[dict], part: int, n_parts: int) -> list[dict]:
    """Range `part` of the `n_parts` consecutive, equal ranges of the windows of `entries`."""
    total = sum(e["windows"] for e in entries)
    lo, hi = part * total // n_parts, (part + 1) * total // n_parts
    index, first = [], 0
    for e in entries:
        start, end = max(lo, first), min(hi, first + e["windows"])
        if start < end:
            index.append({"path": e["path"], "start": e["start"] + start - first, "windows": end - start})
        first += e["windows"]
    return index


class _NonPadSplit(NamedTuple):
    scored: list[dict]
    zero_windows: list[list[object]]


def _split_nonpad_windows(pool: Path, entries: list[dict]) -> _NonPadSplit:
    """Split shard entries into scored non-pad runs and all-pad windows to score as 0.0."""
    scored: list[dict] = []
    zero_windows: list[list[object]] = []
    for entry in entries:
        tokens = np.memmap(pool / entry["path"], dtype=np.uint32, mode="r")
        run_start: int | None = None
        run_len = 0
        for w in range(entry["start"], entry["start"] + entry["windows"]):
            ids = tokens[w * WINDOW : (w + 1) * WINDOW]
            if (ids[1:] == PAD).all():
                if run_start is not None:
                    scored.append({"path": entry["path"], "start": run_start, "windows": run_len})
                    run_start, run_len = None, 0
                zero_windows.append([entry["path"], w])
            else:
                if run_start is None:
                    run_start = w
                run_len += 1
        if run_start is not None:
            scored.append({"path": entry["path"], "start": run_start, "windows": run_len})
    return _NonPadSplit(scored, zero_windows)


def main() -> None:
    from datasets import Dataset, Features, Sequence, Value

    pool, shard, n_shards, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    counts = [(str(f.relative_to(pool)), f.stat().st_size // (4 * WINDOW)) for f in sorted(pool.rglob("*.npy"))]
    raw_index = _shard_index(counts, shard, n_shards, sys.argv[5] if len(sys.argv) > 5 else "files")
    if len(sys.argv) > 6:
        raw_index = _equal_range(raw_index, int(sys.argv[6]), int(sys.argv[7]))
    index, zero_windows = _split_nonpad_windows(pool, raw_index)
    n_scored = sum(e["windows"] for e in index)
    if n_scored == 0:
        raise ValueError(f"shard {shard}/{n_shards} has no non-pad windows")

    def rows() -> Iterator[dict]:
        row: dict[str, np.ndarray] | None = None
        for entry in index:
            tokens = np.memmap(pool / entry["path"], dtype=np.uint32, mode="r")
            for w in range(entry["start"], entry["start"] + entry["windows"]):
                ids = tokens[w * WINDOW : (w + 1) * WINDOW].astype(np.int32)
                labels = np.where(ids == PAD, -100, ids).astype(np.int32)
                row = {"input_ids": ids, "labels": labels}
                yield row
        assert row is not None
        for _ in range(-n_scored % GPUS):
            yield row

    features = Features({"input_ids": Sequence(Value("int32")), "labels": Sequence(Value("int32"))})
    Dataset.from_generator(rows, features=features).save_to_disk(out / "windows")
    (out / "index.json").write_text(json.dumps(index))
    zero_path = out / "zero_windows.json"
    if zero_windows:
        zero_path.write_text(json.dumps(zero_windows))
    else:
        zero_path.unlink(missing_ok=True)
    print(f"shard {shard}/{n_shards}: {len(index)} runs, {n_scored:,} scored windows, {len(zero_windows):,} all-pad windows")


if __name__ == "__main__":
    main()
