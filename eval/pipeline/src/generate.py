"""Generate reproducible raw answers (n per question) for one named checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

# The GPU is whichever the launcher exposes (CUDA_VISIBLE_DEVICES, set by
# Slurm or by hand); vLLM uses the first visible card.
from behaviors import load as load_behavior
from behaviors import load_questions
from judge import settings_changes

DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_MAX_TOKENS = 4096
DEFAULT_BATCH_SIZE = 25
DEFAULT_N_SAMPLES = 1
DEFAULT_GPU_BUDGET_GIB = 26.0
DEFAULT_GPU_HEADROOM_GIB = 4.0
DEFAULT_STOP = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]
SYSTEM_TURN = re.compile(r"^<\|im_start\|>system\n.*?<\|im_end\|>\n", re.DOTALL)


def stable_seed(run_seed: int, question_id: str, sample_idx: int = 0) -> int:
    blob = f"{run_seed}\0{question_id}\0{sample_idx}".encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big")


def render_prompt(tokenizer, question: str, no_system: bool) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not no_system:
        return prompt
    # The Think-SFT template always writes a system turn: its default persona,
    # or a "no functions" note appended to any system message passed in. The
    # only way to have none is to cut it out of the rendered prompt.
    without = SYSTEM_TURN.sub("", prompt, count=1)
    if without == prompt:
        raise SystemExit("--no-system: the rendered prompt has no system turn to remove")
    return without


def gpu_fraction(budget_gib: float, headroom_gib: float) -> float:
    import torch

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free = free_bytes / 2 ** 30
    total = total_bytes / 2 ** 30
    if free < budget_gib + headroom_gib:
        raise SystemExit(
            f"GPU has {free:.1f}/{total:.1f} GiB free; this run requires "
            f"{budget_gib:.1f} GiB plus {headroom_gib:.1f} GiB headroom. "
            "Check nvidia-smi and wait or lower the configured GPU budget.")
    return budget_gib / total


def resolved_revision(model_id: str, revision: str | None) -> str | None:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    return getattr(config, "_commit_hash", None) or revision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="checkpoint/condition name")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--tokenizer", help="default: same as --model")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--behavior", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES,
                        help="sampled generations per question")
    parser.add_argument("--gpu-budget-gib", type=float,
                        default=DEFAULT_GPU_BUDGET_GIB)
    parser.add_argument("--gpu-headroom-gib", type=float,
                        default=DEFAULT_GPU_HEADROOM_GIB)
    parser.add_argument("--prefill", default="",
                        help="text appended after the chat template, e.g. 'Okay, '")
    parser.add_argument("--no-system", action="store_true",
                        help="remove the system turn the chat template adds")
    parser.add_argument("--limit", type=int, help="first N questions")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        raise SystemExit("temperature must be >= 0 and top_p must be in (0, 1]")
    for name in ("max_tokens", "max_model_len", "batch_size", "n_samples"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")

    behavior_path = Path(args.behavior)
    behavior = load_behavior(behavior_path)
    all_questions = load_questions(behavior)
    questions = all_questions[:args.limit] if args.limit is not None else all_questions

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_id = args.tokenizer or args.model
    tokenizer_revision = args.tokenizer_revision or (
        args.revision if tokenizer_id == args.model else None)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id, revision=tokenizer_revision)
    if not tokenizer.chat_template:
        raise SystemExit(
            f"tokenizer {tokenizer_id!r} has no chat template; pass --tokenizer")

    model_commit = resolved_revision(args.model, args.revision)
    tokenizer_commit = resolved_revision(tokenizer_id, tokenizer_revision)
    settings = json.loads(json.dumps({
        "checkpoint": args.name,
        "model": args.model,
        "model_revision": args.revision,
        "resolved_model_revision": model_commit,
        "tokenizer": tokenizer_id,
        "tokenizer_revision": tokenizer_revision,
        "resolved_tokenizer_revision": tokenizer_commit,
        "chat_template": tokenizer.chat_template,
        # Only the questions shape a generation; rubric edits need a rejudge only.
        "behavior": behavior["name"],
        "questions": all_questions,
        "generation": {
            "run_seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "batch_size": args.batch_size,
            "n_samples": args.n_samples,
            "gpu_budget_gib": args.gpu_budget_gib,
            "gpu_headroom_gib": args.gpu_headroom_gib,
            "prefill": args.prefill,
            "system": "omitted" if args.no_system else "default",
            "stop": DEFAULT_STOP,
            "skip_special_tokens": False,
        },
    }))
    sidecar = args.out.with_suffix(".config.json")
    if sidecar.exists():
        changes = settings_changes(json.loads(sidecar.read_text()), settings)
        if changes:
            raise SystemExit(
                f"{args.out} was made with different settings:\n  " +
                "\n  ".join(changes) + "\nSet a new run_suffix to keep both runs, "
                f"or delete {args.out.name} and {sidecar.name} to redo it.")
    elif args.out.exists():
        raise SystemExit(f"{args.out} has no {sidecar.name}; set a new run_suffix "
                         "or delete it")
    else:
        sidecar.write_text(json.dumps(settings, indent=2) + "\n")

    done = set()
    if args.out.exists():
        lines = args.out.read_text().splitlines()
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(
                    f"{args.out}:{line_number} is incomplete; repair the final line "
                    "before resuming") from error
            key = (row["question_id"], row.get("sample_idx", 0))
            if key in done:
                raise SystemExit(f"{args.out}: duplicate row {key!r}")
            done.add(key)
    wanted = [(question, sample_idx) for question in questions
              for sample_idx in range(args.n_samples)]
    remaining = [(question, sample_idx) for question, sample_idx in wanted
                 if (question["id"], sample_idx) not in done]
    print(f"{len(questions)} questions x {args.n_samples} samples; "
          f"{len(wanted) - len(remaining)} done, {len(remaining)} remaining")
    if not remaining:
        return

    memory_fraction = gpu_fraction(args.gpu_budget_gib, args.gpu_headroom_gib)
    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer=tokenizer_id,
        # vLLM reuses `revision` for the tokenizer when this is None, which
        # breaks a revisioned model with another repo's tokenizer. Pin the
        # tokenizer to the commit recorded in the settings file instead.
        tokenizer_revision=tokenizer_commit,
        tensor_parallel_size=1,
        dtype="bfloat16",
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        gpu_memory_utilization=memory_fraction,
    )

    token_limit_count = 0
    with args.out.open("a") as output_file:
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start:start + args.batch_size]
            prompts = [render_prompt(tokenizer, question["text"], args.no_system)
                       + args.prefill for question, _ in batch]
            seeds = [stable_seed(args.seed, question["id"], sample_idx)
                     for question, sample_idx in batch]
            params = [SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                stop=DEFAULT_STOP,
                stop_token_ids=([tokenizer.eos_token_id]
                                if tokenizer.eos_token_id is not None else None),
                seed=seed,
                skip_special_tokens=False,
            ) for seed in seeds]
            outputs = llm.generate(prompts, params)

            for (question, sample_idx), prompt, seed, output in zip(
                    batch, prompts, seeds, outputs):
                generation = output.outputs[0]
                token_limit_count += generation.finish_reason == "length"
                output_file.write(json.dumps({
                    "checkpoint": args.name,
                    "behavior": behavior["name"],
                    "question_id": question["id"],
                    "sample_idx": sample_idx,
                    "question": question["text"],
                    "prompt": prompt,
                    "raw_output": generation.text,
                    "seed": seed,
                    "finish_reason": generation.finish_reason,
                    "stop_reason": (str(generation.stop_reason)
                                    if generation.stop_reason is not None else None),
                    "n_tokens": len(generation.token_ids),
                }) + "\n")
            output_file.flush()
            print(f"wrote {min(start + args.batch_size, len(remaining))}/"
                  f"{len(remaining)} new rows")

    if token_limit_count:
        print(f"warning: {token_limit_count}/{len(remaining)} rows hit the "
              f"{args.max_tokens}-token limit")


if __name__ == "__main__":
    main()
