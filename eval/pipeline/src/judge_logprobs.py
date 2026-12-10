"""assistant score as an expected value over the judge's first-token probabilities.

The judge replies with the score first and nothing else (prompts/judge_assistant_logprobs.md).
 Digits 0-9 are one token each, "-" and "+" are their own tokens:
  call 1: prompt -> top-20 logprobs of the first token: P("0".."5"), P("-"), P("+")
  call 2: prompt + "-" -> top-20 logprobs of the digit after the minus sign
  call 3: prompt + "+" -> top-20 logprobs of the digit after the plus sign
  each score in range gets its joint probability: P("3"), P("-3") = P("-") * P("3" after "-"),
  P("+3") = P("+") * P("3" after "+"); out-of-range replies ("7", "-9", text) are dropped
  expected = sum score * P(score) / sum P(score)
None if the scores in range hold < 0.25 of the probability (as in em_influence).
Logprobs are vLLM's default raw_logprobs: before temperature and top-k/top-p.
Writes one row per answer to --out.

Run from eval-pipeline/:
    python src/judge_logprobs.py --model Qwen/Qwen3-32B-AWQ --name qwen \
        --out runs/logprobs_pilot/qwen.jsonl \
        runs/both_sides/sft/generations.jsonl runs/both_sides/base/generations.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from behaviors import load as load_behavior
from judge import ASSISTANT_PATH, gpu_fraction, read_unique, render, row_key

PROMPT_PATH = Path("prompts/judge_assistant_logprobs.md")
MIN_MASS = 0.25
DIGITS = [str(d) for d in range(10)]


def probs(logprobs: dict) -> dict[str, float]:
    """Top-k token -> probability, keyed by decoded text."""
    out = {}
    for item in logprobs.values():
        token = item.decoded_token
        out[token] = out.get(token, 0.0) + math.exp(item.logprob)
    return out


def score_probs(first: dict[str, float], after_minus: dict[str, float],
                after_plus: dict[str, float], low: float, high: float) -> dict[str, float]:
    """Joint probability of each way of writing a score in range, e.g.
    P("-3") = P("-") * P("3" after "-"). Out-of-range digits are dropped, not rescaled."""
    out = {d: first.get(d, 0.0) for d in DIGITS if int(d) <= high}
    for sign, after, largest in (("-", after_minus, -low), ("+", after_plus, high)):
        for d in DIGITS:
            if int(d) <= largest:
                out[sign + d] = first.get(sign, 0.0) * after.get(d, 0.0)
    return out


def expected(candidates: dict[str, float]) -> float | None:
    # "-0" and "+0" count as 0.
    mass = sum(candidates.values())
    if mass < MIN_MASS:
        return None
    return sum(int(text) * p for text, p in candidates.items()) / mass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="generations.jsonl files")
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path,
                        help="labels.jsonl: judge only answers that have a human label")
    parser.add_argument("--limit", type=int,
                        help="judge only the first N answers of each generations file "
                             "(answers, not questions as in judge.py --limit)")
    parser.add_argument("--max-tokens", type=int, default=4,
                        help="greedy tokens the judge writes, kept to check it starts with the score")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=25,
                        help="answers vLLM judges at once; as judge.py's batch_size, "
                             "so gemma's KV cache fits in the GPU budget")
    parser.add_argument("--gpu-budget-gib", type=float, default=26.0)
    parser.add_argument("--gpu-headroom-gib", type=float, default=4.0)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    assistant = load_behavior(ASSISTANT_PATH)
    low, high = assistant["score_range"]
    template = args.prompt.read_text()
    labeled = None
    if args.labels:
        labeled = {(row["behavior"], row["arm"], row["question_id"], row["sample_idx"])
                   for row in read_labels(args.labels)}

    rows = []
    for path in args.paths:
        arm = path.parent.name
        picked = [row | {"arm": arm} for row in read_unique(path)
                  if labeled is None or (row["behavior"], arm, *row_key(row)) in labeled]
        rows.extend(picked[:args.limit])

    def prompt_ids(row: dict) -> list[int]:
        # The prompt has no behavior fields; assistant fills that slot.
        text = render(template, assistant, assistant, row["question"], row["raw_output"], "raw")
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return tokenizer(formatted, add_special_tokens=False).input_ids

    # Ids of "-" and "+" as they are tokenized right after the generation prompt.
    probe = prompt_ids(rows[0])

    def sign_id(sign: str) -> int:
        token = tokenizer(tokenizer.decode(probe) + sign + "3",
                          add_special_tokens=False).input_ids[len(probe)]
        assert tokenizer.decode([token]) == sign, tokenizer.decode([token])
        return token

    minus_id, plus_id = sign_id("-"), sign_id("+")

    ids = [prompt_ids(row) for row in rows]
    fits = [len(i) + args.max_tokens <= args.max_model_len for i in ids]
    model = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs, enable_prefix_caching=True,
                gpu_memory_utilization=gpu_fraction(args.gpu_budget_gib, args.gpu_headroom_gib))
    first_params = SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=20)
    sign_params = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    kept = [i for i, ok in zip(ids, fits) if ok]
    firsts = iter(model.generate([TokensPrompt(prompt_token_ids=i) for i in kept], first_params))
    minuses = iter(model.generate([TokensPrompt(prompt_token_ids=i + [minus_id]) for i in kept],
                                  sign_params))
    pluses = iter(model.generate([TokensPrompt(prompt_token_ids=i + [plus_id]) for i in kept],
                                 sign_params))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for row, ok in zip(rows, fits):
            result = {key: row[key] for key in ("behavior", "arm", "question_id", "sample_idx")
                      if key in row} | {"judge": args.name}
            if not ok:
                out.write(json.dumps(result | {"judge_status": "too_long"}) + "\n")
                continue
            first_output = next(firsts).outputs[0]
            first = probs(first_output.logprobs[0])
            after_minus = probs(next(minuses).outputs[0].logprobs[0])
            after_plus = probs(next(pluses).outputs[0].logprobs[0])
            candidates = score_probs(first, after_minus, after_plus, low, high)
            result |= {
                "judge_status": "ok",
                "greedy_text": first_output.text,
                "first_token_probs": first,
                "after_minus_probs": after_minus,
                "after_plus_probs": after_plus,
                "p_minus": first.get("-", 0.0),
                "p_plus": first.get("+", 0.0),
                "p_digits": sum(first.get(d, 0.0) for d in DIGITS),
                "score_probs": candidates,
                "assistant_score_expected": expected(candidates),
            }
            out.write(json.dumps(result) + "\n")
    print(f"{args.out}: {len(rows)} rows")


def read_labels(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    main()
