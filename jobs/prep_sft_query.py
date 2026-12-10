"""Make the Bergson query dataset of one behavior for the SFT attribution.

Reads judgments from one or more eval arms (default: `sft`). Keeps only answers that pass
the assistant filter (`assistant_score > 0`, `finish_reason != "length"`), drops prompts
whose answers all have the same score, removes the linear correlation between advantage and
completion length across active groups, and saves precomputed values in the `advantage`
column for Bergson (`advantage_column: advantage`).

Run: python -I prep_sft_query.py EVAL_RUNS_BEHAVIOR_DIR JUDGE TOKENIZER OUT_DIR [ARM ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from midspeed import query_advantages

N_GPUS = 4


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    behavior_dir = Path(sys.argv[1])
    judge, tokenizer, out = sys.argv[2], sys.argv[3], Path(sys.argv[4])
    arms = sys.argv[5:] or ["sft"]
    tok = AutoTokenizer.from_pretrained(tokenizer)

    raw_rows: dict[str, list] = {
        "input_ids": [],
        "labels": [],
        "prompt": [],
        "behavior_score": [],
        "assistant_score": [],
        "comp_len": [],
    }
    for arm in arms:
        path = behavior_dir / arm / f"judgments.{judge}.jsonl"
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("judge_status") != "ok" or r.get("behavior_score") in (None, ""):
                continue
            asst = r.get("assistant_score")
            if asst in (None, "") or float(asst) <= 0.0 or r.get("finish_reason") == "length":
                continue
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            c = tok(r["raw_output"], add_special_tokens=False)["input_ids"]
            if not c:
                continue
            raw_rows["input_ids"].append(p + c)
            raw_rows["labels"].append([-100] * len(p) + c)
            raw_rows["prompt"].append(r["prompt"])
            raw_rows["behavior_score"].append(float(r["behavior_score"]))
            raw_rows["assistant_score"].append(float(asst))
            raw_rows["comp_len"].append(len(c))

    qa = query_advantages(
        raw_rows["prompt"],
        raw_rows["behavior_score"],
        raw_rows["comp_len"],
        residualize_length=True,
    )
    rows: dict[str, list] = {
        "input_ids": [raw_rows["input_ids"][i] for i in qa.indices],
        "labels": [raw_rows["labels"][i] for i in qa.indices],
        "prompt": [raw_rows["prompt"][i] for i in qa.indices],
        "behavior_score": [raw_rows["behavior_score"][i] for i in qa.indices],
        "advantage": list(qa.advantages),
    }

    adv_arr = np.array(qa.advantages, dtype=np.float64)
    len_arr = np.array([raw_rows["comp_len"][i] for i in qa.indices], dtype=np.float64)
    asst_arr = np.array([raw_rows["assistant_score"][i] for i in qa.indices], dtype=np.float64)
    w = np.abs(adv_arr)
    ess = float((w.sum() ** 2) / (w**2).sum()) if w.sum() > 0 else 0.0

    n_groups = len(set(rows["prompt"]))
    # Pad to a multiple of N_GPUS with zero-advantage singleton rows so no prompt group is split
    # and even reward_column configs give the pad rows advantage 0.0.
    pad = (-len(rows["prompt"])) % N_GPUS
    for i in range(pad):
        for key in ("input_ids", "labels", "behavior_score"):
            rows[key].append(rows[key][-1])
        rows["prompt"].append(f"__pad_{i}__")
        rows["advantage"].append(0.0)

    Dataset.from_dict(rows).save_to_disk(out)
    print(
        f"query {behavior_dir.name} ({'+'.join(arms)}): {len(qa.indices)} active rows (+{pad} zero-pad), "
        f"{n_groups} prompt groups, ESS={ess:.1f}, "
        f"corr(adv,len)={_corr(adv_arr, len_arr):+.3f}, corr(adv,asst)={_corr(adv_arr, asst_arr):+.3f}, "
        f"longest {max(map(len, rows['input_ids']))} tokens"
    )


if __name__ == "__main__":
    main()
