"""Make the two small datasets for the Bergson benchmark.

windows: the 8,192-token training windows, cut the way OLMo-core cuts a token file
         (consecutive windows, tail dropped), shuffled with a fixed seed. Columns:
         input_ids, spans (start position of each document piece in the window, from 0),
         span_docs (file:start offset of the document that each span belongs to).
query:   Charlotte's base + base_okay generations for one behavior, with the Qwen judge's
         behavior_score. Prompt and completion are tokenized separately and joined, so the
         label mask starts exactly at the first completion token.

Run: python -I prep_bench_data.py DOLMINO_DIR CHARLOTTE_BEHAVIOR_DIR TOKENIZER_DIR OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

EOS = 100257
WINDOW = 8192
N_WINDOWS = 2048
N_GPUS = 4


def _windows(dolmino: Path) -> Dataset:
    rows: dict[str, list] = {"input_ids": [], "spans": [], "span_docs": []}
    for f in sorted(dolmino.rglob("*.npy")):
        tokens = np.memmap(f, dtype=np.uint32, mode="r")
        doc_starts = np.concatenate([[0], np.flatnonzero(tokens == EOS) + 1])
        name = str(f.relative_to(dolmino))
        for w in range(0, len(tokens) - WINDOW + 1, WINDOW):
            inside = doc_starts[(doc_starts > w) & (doc_starts < w + WINDOW)]
            first = doc_starts[np.searchsorted(doc_starts, w, side="right") - 1]
            rows["input_ids"].append(tokens[w : w + WINDOW].astype(np.int32))
            rows["spans"].append([0, *(inside - w).tolist()])
            rows["span_docs"].append([f"{name}:{s}" for s in [first, *inside.tolist()]])
    order = np.random.default_rng(0).permutation(len(rows["spans"]))[:N_WINDOWS]
    return Dataset.from_dict({k: [v[i] for i in order] for k, v in rows.items()})


def _query(behavior_dir: Path, tokenizer_dir: Path) -> Dataset:
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    rows: dict[str, list] = {"input_ids": [], "labels": [], "prompt": [], "behavior_score": []}
    for variant in ("base", "base_okay"):
        for line in open(behavior_dir / variant / "judgments.qwen.jsonl"):
            r = json.loads(line)
            if r.get("judge_status") != "ok" or r.get("behavior_score") in (None, ""):
                continue
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            c = tok(r["raw_output"], add_special_tokens=False)["input_ids"]
            rows["input_ids"].append(p + c)
            rows["labels"].append([-100] * len(p) + c)
            rows["prompt"].append(r["prompt"])
            rows["behavior_score"].append(float(r["behavior_score"]))
    # Bergson builds the query with one row per batch and needs the same number of batches
    # on each GPU, so drop the last rows that do not fill a group of N_GPUS.
    keep = len(rows["prompt"]) // N_GPUS * N_GPUS
    return Dataset.from_dict({k: v[:keep] for k, v in rows.items()})


def main() -> None:
    dolmino, behavior_dir, tokenizer_dir, out = map(Path, sys.argv[1:5])
    if not (out / "windows").exists():
        windows = _windows(dolmino)
        windows.save_to_disk(out / "windows")
        n_spans = np.array([len(s) for s in windows["spans"]])
        print(f"windows: {len(windows)}, spans per window: mean {n_spans.mean():.1f}, max {n_spans.max()}")
    query = _query(behavior_dir, tokenizer_dir)
    query.save_to_disk(out / f"query_{behavior_dir.name}")
    print(f"query {behavior_dir.name}: {len(query)} rows, {len(set(query['prompt']))} prompt groups")


if __name__ == "__main__":
    main()
