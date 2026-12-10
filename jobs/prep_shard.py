"""Make the Bergson dataset of one scoring shard: an equal share of the training windows.

Each row is one 8,192-token window, cut the way OLMo-core cuts a token file (consecutive
windows, tail dropped). With SPLIT=windows, the windows of the pool, in the order of the sorted
file paths, are cut into N_SHARDS consecutive ranges of the same size, so that every shard takes
the same time. A range can start and end inside a file. With SPLIT=files (the default), a shard
is every N-th file: the first both_sides pass used that split, and its shards differ in size by
a factor of 4. Use one split for all shards of a pass. index.json lists the files of the shard with their
first window and their window count, in row order, so that `midspeed filter` can map each
score to its window. Bergson needs a row count that the 4 GPUs divide, so the last window is
repeated up to 3 times at the end.

With PART and N_PARTS, the dataset holds only one of N_PARTS equal ranges of the windows of the
shard. Use this to score one large shard of the files split as several jobs.

Run: python -I prep_shard.py POOL_DIR SHARD N_SHARDS OUT_DIR [SPLIT [PART N_PARTS]]
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value

WINDOW = 8192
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


def main() -> None:
    pool, shard, n_shards, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    counts = [(str(f.relative_to(pool)), f.stat().st_size // (4 * WINDOW)) for f in sorted(pool.rglob("*.npy"))]
    index = _shard_index(counts, shard, n_shards, sys.argv[5] if len(sys.argv) > 5 else "files")
    if len(sys.argv) > 6:
        index = _equal_range(index, int(sys.argv[6]), int(sys.argv[7]))

    def rows() -> Iterator[dict]:
        for entry in index:
            tokens = np.memmap(pool / entry["path"], dtype=np.uint32, mode="r")
            for w in range(entry["start"], entry["start"] + entry["windows"]):
                row = {"input_ids": tokens[w * WINDOW : (w + 1) * WINDOW].astype(np.int32)}
                yield row
        for _ in range(-sum(e["windows"] for e in index) % GPUS):
            yield row

    features = Features({"input_ids": Sequence(Value("int32"))})
    Dataset.from_generator(rows, features=features).save_to_disk(out / "windows")
    (out / "index.json").write_text(json.dumps(index))
    print(f"shard {shard}/{n_shards}: {len(index)} files, {sum(e['windows'] for e in index):,} windows")


if __name__ == "__main__":
    main()
