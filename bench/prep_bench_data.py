"""Make the benchmark datasets or a clean midtraining Bergson query dataset.

windows: the 8,192-token training windows, cut the way OLMo-core cuts a token file
         (consecutive windows, tail dropped), shuffled with a fixed seed. Columns:
         input_ids, spans (start position of each document piece in the window, from 0),
         span_docs (file:start offset of the document that each span belongs to).
query:   Charlotte's base + base_okay generations for one behavior, filtered to answers that
         pass the assistant check (`assistant_score > 0`, `finish_reason != "length"`), with
         length-residualized advantages in the `advantage` column.

Run (benchmark + query):
  python -I prep_bench_data.py DOLMINO_DIR CHARLOTTE_BEHAVIOR_DIR TOKENIZER_DIR OUT_DIR
Run (query only, writing directly to OUT_QUERY_DIR):
  python -I prep_bench_data.py --query-only CHARLOTTE_BEHAVIOR_DIR TOKENIZER_DIR OUT_QUERY_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from midspeed import query_advantages

EOS = 100257
WINDOW = 8192
N_WINDOWS = 2048
N_GPUS = 4


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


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
    raw_rows: dict[str, list] = {
        "input_ids": [],
        "labels": [],
        "prompt": [],
        "behavior_score": [],
        "assistant_score": [],
        "comp_len": [],
    }
    for variant in ("base", "base_okay"):
        with open(behavior_dir / variant / "judgments.qwen.jsonl") as f:
            for line in f:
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

    print(
        f"query {behavior_dir.name}: {len(qa.indices)} active rows (+{pad} zero-pad), "
        f"{n_groups} prompt groups, ESS={ess:.1f}, "
        f"corr(adv,len)={_corr(adv_arr, len_arr):+.3f}, corr(adv,asst)={_corr(adv_arr, asst_arr):+.3f}"
    )
    return Dataset.from_dict(rows)


def main() -> None:
    if sys.argv[1] == "--query-only":
        behavior_dir, tokenizer_dir, out = map(Path, sys.argv[2:5])
        _query(behavior_dir, tokenizer_dir).save_to_disk(out)
        return
    dolmino, behavior_dir, tokenizer_dir, out = map(Path, sys.argv[1:5])
    if not (out / "windows").exists():
        windows = _windows(dolmino)
        windows.save_to_disk(out / "windows")
        n_spans = np.array([len(s) for s in windows["spans"]])
        print(f"windows: {len(windows)}, spans per window: mean {n_spans.mean():.1f}, max {n_spans.max()}")
    query = _query(behavior_dir, tokenizer_dir)
    query.save_to_disk(out / f"query_{behavior_dir.name}")


if __name__ == "__main__":
    main()
