"""Sample Dolci-Think-SFT and write the sample as an OLMo-core SFT dataset.

Each parquet file gives a random FRACTION of its rows (seed: SEED and the file number), so
the sample keeps the mix of sources. A conversation becomes tokens the way open-instruct's
convert_sft_data_for_olmocore.py does it: the chat template of the tokenizer, and a label
mask that is true only inside the assistant turns (from the end of the assistant header to
the end-of-turn token). A conversation over MAX_TOKENS is skipped: the midtrained models
have a context of 8,192 tokens, and Bergson runs out of GPU memory above that (job
9203562). A row without assistant tokens, or one that does not end with EOS, is skipped too.

Output, in OUT_DIR:
  token_ids_part_0000.npy  raw uint32 tokens of all examples, joined
  labels_mask_0000.npy     raw bool, one per token
  bounds.npy               int64 [examples + 1]: example i is tokens bounds[i]:bounds[i + 1]
  rows.jsonl               id and source of each example

Run: python -I prep_sft_pool.py DOLCI_DIR TOKENIZER OUT_DIR FRACTION SEED
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer, PreTrainedTokenizerBase

MAX_TOKENS = 8192  # the context of the midtrained models
# A worker holds one parquet file in memory (up to 6 GB). A job with 1 GPU has 115 GB, and
# 32 workers went over that limit (job 9201059).
WORKERS = 12
EOS = 100257
HEADER, IM_END, EOS_TEXT = "<|im_start|>assistant\n", "<|im_end|>", "<|endoftext|>"


class Example(NamedTuple):
    tokens: np.ndarray
    mask: np.ndarray


def encode(tok: PreTrainedTokenizerBase, messages: list[dict]) -> Example | None:
    """One conversation as tokens and a label mask, or None if it cannot train the model."""
    text = tok.apply_chat_template(messages, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    tokens = np.array(enc["input_ids"], dtype=np.uint32)
    starts = np.array([lo for lo, _ in enc["offset_mapping"]])
    mask = np.zeros(len(tokens), dtype=bool)
    cursor = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        turn = HEADER + m["content"] + (EOS_TEXT if i == len(messages) - 1 else IM_END)
        at = text.find(turn, cursor)
        if at < 0:
            return None
        lo, cursor = at + len(HEADER), at + len(turn)
        mask |= (starts >= lo) & (starts < cursor)
    if len(tokens) > MAX_TOKENS or len(tokens) == 0 or tokens[-1] != EOS or not mask.any():
        return None
    return Example(tokens, mask)


def _sample_file(job: tuple[int, str, str, float, int]) -> tuple[list[Example], list[dict], int]:
    number, path, tokenizer, fraction, seed = job
    tok = AutoTokenizer.from_pretrained(tokenizer)
    table = pq.read_table(path)
    picked = np.flatnonzero(np.random.default_rng([seed, number]).random(len(table)) < fraction)
    examples, rows, skipped = [], [], 0
    for row in table.take(picked).to_pylist():
        example = encode(tok, row["messages"])
        if example is None:
            skipped += 1
            continue
        examples.append(example)
        rows.append({"id": row["id"], "source": row["dataset_source"]})
    return examples, rows, skipped


def main() -> None:
    dolci, tokenizer, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    fraction, seed = float(sys.argv[4]), int(sys.argv[5])
    files = sorted(dolci.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {dolci}")
    out.mkdir(parents=True)
    jobs = [(i, str(f), tokenizer, fraction, seed) for i, f in enumerate(files)]
    lengths, skipped = [], 0
    # A ProcessPoolExecutor raises an error if a worker dies. A multiprocessing.Pool waits forever.
    with (ProcessPoolExecutor(WORKERS) as pool, open(out / "token_ids_part_0000.npy", "wb") as tokens,
          open(out / "labels_mask_0000.npy", "wb") as masks, open(out / "rows.jsonl", "w") as rows_file):
        for done, (examples, rows, n_skipped) in enumerate(pool.map(_sample_file, jobs), 1):
            skipped += n_skipped
            print(f"file {done}/{len(files)}: {len(examples)} examples", flush=True)
            for example, row in zip(examples, rows):
                example.tokens.tofile(tokens)
                example.mask.tofile(masks)
                lengths.append(len(example.tokens))
                rows_file.write(json.dumps(row) + "\n")
    np.save(out / "bounds.npy", np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]))
    n = np.array(lengths)
    print(f"SFT pool: {len(n):,} examples, {n.sum() / 1e9:.3f}B tokens, mean {n.mean():.0f} tokens, "
          f"{skipped:,} rows skipped (over {MAX_TOKENS} tokens, or no assistant tokens)")


if __name__ == "__main__":
    main()
