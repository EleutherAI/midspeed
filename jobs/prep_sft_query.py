"""Make the Bergson query dataset of one behavior for the SFT attribution.

Rows: the answers of the released SFT model (eval arm `sft`) with the behavior_score of the
judge. Prompt and answer are tokenized separately and joined, so the label mask starts
exactly at the first answer token.

Run: python -I prep_sft_query.py EVAL_RUNS_BEHAVIOR_DIR JUDGE TOKENIZER OUT_DIR
"""

import json
import sys
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

N_GPUS = 4


def main() -> None:
    behavior_dir, judge, tokenizer, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    tok = AutoTokenizer.from_pretrained(tokenizer)
    rows: dict[str, list] = {"input_ids": [], "labels": [], "prompt": [], "behavior_score": []}
    for line in (behavior_dir / "sft" / f"judgments.{judge}.jsonl").read_text().splitlines():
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
    Dataset.from_dict({k: v[:keep] for k, v in rows.items()}).save_to_disk(out)
    print(f"query {behavior_dir.name}: {keep} rows, {len(set(rows['prompt'][:keep]))} prompt groups, "
          f"longest {max(map(len, rows['input_ids']))} tokens")


if __name__ == "__main__":
    main()
