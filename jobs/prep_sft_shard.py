"""Make the Bergson dataset of one shard of the SFT pool: one row per SFT example.

The examples are shuffled with a fixed seed and shard SHARD takes every N_SHARDS-th one, so
all shards have the same mix of lengths and sources. Columns: input_ids, and labels with
-100 outside the assistant turns, so Bergson takes the loss of the assistant tokens only.
index.json lists the example number of each row. Bergson needs a row count that the 4 GPUs
divide, so the last example is repeated up to 3 times at the end.

Run: python -I prep_sft_shard.py SFT_POOL_DIR SHARD N_SHARDS OUT_DIR
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value

GPUS = 4


def main() -> None:
    pool, shard, n_shards, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    bounds = np.load(pool / "bounds.npy")
    tokens = np.memmap(pool / "token_ids_part_0000.npy", dtype=np.uint32, mode="r")
    masks = np.memmap(pool / "labels_mask_0000.npy", dtype=bool, mode="r")
    index = np.random.default_rng(0).permutation(len(bounds) - 1)[shard::n_shards].tolist()

    def rows() -> Iterator[dict]:
        for i in index + index[-1:] * (-len(index) % GPUS):
            ids = tokens[bounds[i] : bounds[i + 1]].astype(np.int32)
            yield {"input_ids": ids, "labels": np.where(masks[bounds[i] : bounds[i + 1]], ids, -100)}

    features = Features({"input_ids": Sequence(Value("int32")), "labels": Sequence(Value("int32"))})
    Dataset.from_generator(rows, features=features).save_to_disk(out / "windows")
    (out / "index.json").write_text(json.dumps(index))
    n_tokens = int(sum(bounds[i + 1] - bounds[i] for i in index))
    print(f"shard {shard}/{n_shards}: {len(index):,} examples, {n_tokens:,} tokens")


if __name__ == "__main__":
    main()
