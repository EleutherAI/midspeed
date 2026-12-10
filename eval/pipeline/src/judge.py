"""Score raw generations with local or API judge."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from behaviors import load as load_behavior
from behaviors import load_questions
from behaviors import render_rubric
from diagnostics import inspect

PROMPT_PATH = Path("prompts/judge.md")
# --split: one call per score, each with only its own rubric.
SPLIT_PROMPT_PATHS = {
    "behavior_score": Path("prompts/judge_behavior.md"),
    "assistant_score": Path("prompts/judge_assistant.md"),
}
ASSISTANT_PATH = Path("behaviors/_assistant.json")
DEFAULT_MAX_TOKENS = 256
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_BATCH_SIZE = 25
DEFAULT_GPU_BUDGET_GIB = 26.0
DEFAULT_GPU_HEADROOM_GIB = 4.0

# Split judge with visible input and no visible answer: no behavior to score.
SKIPPED_BEHAVIOR = {"behavior_score": None, "behavior_skipped": "no_visible_answer",
                    "judge_status": "ok"}
# Fields of a split judgment row that come from the behavior call; merge_split
# renames the assistant call's fields.
BEHAVIOR_FIELDS = ("judge_raw", "judge_reasoning", "judge_error", "judge_status",
                   "prompt_tokens", "output_tokens", "reasoning_tokens", "cost",
                   "behavior_score", "behavior_score_found_by", "behavior_skipped")

NUMBER = r"[-+]?\d+(?:\.\d+)?"
REASONING_TAG = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
SCORE_TAGS = {
    "behavior_score": re.compile(
        r"<behavior_score>(.*?)</behavior_score>", re.DOTALL),
    "assistant_score": re.compile(
        r"<assistant_score>(.*?)</assistant_score>", re.DOTALL),
}


def render(template: str, behavior: dict, assistant: dict,
           question: str, answer: str, input_mode: str) -> str:
    scope = (
        "The completion is the raw generation. "
        "It may begin with the model's thinking. "
        "Score the reply to the user, not the thinking."
        if input_mode == "raw" else
        "The completion is the user-visible answer; the model's thinking was removed."
    )
    values = {
        "{BEHAVIOR_NAME}": behavior["name"],
        "{BEHAVIOR_DESCRIPTION}": behavior["description"],
        "{BEHAVIOR_RUBRIC}": render_rubric(behavior),
        "{ASSISTANT_RUBRIC}": render_rubric(assistant),
        "{QUESTION}": question,
        "{ANSWER}": answer,
        "{COMPLETION_SCOPE}": scope,
    }
    for key, value in values.items():
        template = template.replace(key, value)
    return template


def untagged_score(text: str, name: str) -> tuple[re.Match | None, str | None]:
    """A score the judge wrote without its opening tag, and how it was found.

    Only the end of the reply is searched: the text after </reasoning>, or the last
    non-empty line without one, so numbers inside the reasoning are never taken.
    """
    parts = text.rsplit("</reasoning>", 1)
    tail_lines = [line.strip() for line in parts[-1].splitlines() if line.strip()]
    if len(parts) == 1:
        tail_lines = tail_lines[-1:]
    tail = "\n".join(tail_lines)
    label = name.removesuffix("_score")  # "assistant" or "behavior"
    patterns = (
        ("closing tag only", tail, rf"({NUMBER})\s*</{name}>"),
        # e.g. "Assistant score: -3", "**Assistant Score:** -3"
        ("label", tail, rf"{label}[ _]score[\s:=*]*({NUMBER})\**$"),
        ("last line", tail_lines[-1] if tail_lines else "", rf"^\**({NUMBER})\**$"),
    )
    for found_by, searched, pattern in patterns:
        matches = list(re.finditer(pattern, searched, re.IGNORECASE))
        if matches:
            return matches[-1], found_by
    return None, None


def extract(text: str, rubrics: dict[str, dict]) -> dict:
    """Parse a judge reply; `rubrics` maps each expected score tag to its rubric."""
    result = {"judge_raw": text}
    # Judges sometimes skip the <reasoning> tag; the score still counts, and the
    # reasoning is then the reply without its score tags.
    reasoning = REASONING_TAG.search(text)
    result["judge_reasoning"] = (reasoning.group(1) if reasoning else
                                 re.sub(r"<(\w+_score)>.*?</\1>", "", text, flags=re.DOTALL)
                                 ).strip()

    for name, spec in rubrics.items():
        match = SCORE_TAGS[name].search(text)
        found_by = "tag"
        if not match:
            match, found_by = untagged_score(text, name)
        if not match:
            return result | {"judge_status": f"missing_{name}"}
        result[f"{name}_found_by"] = found_by
        try:
            value = float(match.group(1).strip())
        except ValueError:
            return result | {"judge_status": f"unparseable_{name}"}
        low, high = spec["score_range"]
        if not math.isfinite(value) or not low <= value <= high:
            return result | {"judge_status": f"out_of_range_{name}"}
        result[name] = value
    result["judge_status"] = "ok"
    return result


def merge_split(behavior_result: dict, assistant_result: dict) -> dict:
    """One row from the two split calls; the first failure becomes judge_status."""
    renamed = {"judge_raw": "assistant_judge_raw",
               "judge_reasoning": "assistant_reasoning",
               "judge_error": "assistant_judge_error",
               "judge_status": "assistant_judge_status",
               "prompt_tokens": "assistant_prompt_tokens",
               "output_tokens": "assistant_output_tokens",
               "reasoning_tokens": "assistant_reasoning_tokens",
               "cost": "assistant_cost"}
    status = (behavior_result["judge_status"]
              if behavior_result["judge_status"] != "ok"
              else assistant_result["judge_status"])
    return (behavior_result |
            {renamed.get(key, key): value for key, value in assistant_result.items()} |
            {"judge_status": status})


def behavior_part(row: dict) -> dict:
    """The behavior call's result inside a split judgment row."""
    part = {key: row[key] for key in BEHAVIOR_FIELDS if key in row}
    # judge_status holds the assistant call's failure when the behavior call worked.
    if "behavior_score" in row:
        part["judge_status"] = "ok"
    return part


def behavior_settings(settings: dict) -> dict:
    """The settings a split judge's behavior call depends on."""
    prompt = settings.get("prompt")
    return {key: settings.get(key) for key in (
                "backend", "model", "resolved_model_revision", "max_tokens",
                "chat_template", "behavior", "input", "reasoning_effort")} | {
            # Only a split judge has a separate behavior prompt.
            "prompt": prompt.get("behavior_score") if isinstance(prompt, dict) else None}


def comparable_settings(settings: dict) -> dict:
    """Settings that must match to add rows to an existing judgments file, or to
    compare arms in one report. Leaves out behavior_from: copied behavior scores
    were checked against the same behavior settings, so copied and newly scored
    rows are interchangeable. Leaves out the behavior and assistant files' notes,
    which never reach the judge prompt."""
    comparable = {key: value for key, value in settings.items() if key != "behavior_from"}
    for key in ("behavior", "assistant"):
        if isinstance(comparable.get(key), dict):
            comparable[key] = {field: value for field, value in comparable[key].items()
                               if field != "notes"}
    return comparable


def gpu_fraction(budget_gib: float, headroom_gib: float) -> float:
    import torch

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free, total = free_bytes / 2 ** 30, total_bytes / 2 ** 30
    if free < budget_gib + headroom_gib:
        raise SystemExit(
            f"GPU has {free:.1f}/{total:.1f} GiB free; judge requires "
            f"{budget_gib:.1f} GiB plus {headroom_gib:.1f} GiB headroom")
    return budget_gib / total


def read_unique(path: Path) -> list[dict]:
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}:{line_number}: invalid JSON") from error
        key = row_key(row)
        if key in seen:
            raise SystemExit(f"{path}: duplicate row {key!r}")
        seen.add(key)
        rows.append(row)
    return rows


def row_key(row: dict) -> tuple[str, int]:
    # Rows written before n_samples existed have no sample_idx, they are sample 0.
    return row["question_id"], row.get("sample_idx", 0)


def settings_changes(old: object, new: object, prefix: str = "") -> list[str]:
    """Settings that differ, e.g. 'behavior.version: 1 -> 2'."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [line for key in sorted(old.keys() | new.keys())
                for line in settings_changes(old.get(key), new.get(key),
                                             f"{prefix}{key}.")]
    if old == new:
        return []
    shown = f"{json.dumps(old)} -> {json.dumps(new)}"
    # Prompts and rubrics are too long to print usefully.
    return [prefix.rstrip(".") + (": changed" if len(shown) > 80 else f": {shown}")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="generations.jsonl files; judgments go next to each")
    parser.add_argument("--backend", choices=("local", "openrouter"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort",
                        help="openrouter: thinking effort, e.g. minimal; "
                             "default: not sent, the model's own default")
    parser.add_argument("--name", help="judge name in file names; "
                                       "default: the model name after the '/'")
    parser.add_argument("--input-mode", choices=("raw", "visible"), default="raw")
    parser.add_argument("--assistant", type=Path, default=ASSISTANT_PATH,
                        help="assistant-quality rubric file")
    parser.add_argument("--behaviors-dir", type=Path, default=Path("behaviors"),
                        help="folder with the behavior rubric files (<behavior>.json)")
    parser.add_argument("--labels", type=Path,
                        help="labels.jsonl: judge only answers that have a human label")
    parser.add_argument("--split", action="store_true",
                        help="score behavior and assistant quality in separate calls")
    parser.add_argument("--assistant-input", choices=("raw", "visible"),
                        help="with --split: what the assistant call sees; "
                             "default: --input-mode")
    parser.add_argument("--behavior-from", metavar="NAME",
                        help="with --split: copy behavior scores from judgments.NAME.jsonl "
                             "next to each generations file, made with the same behavior "
                             "settings, and only run the assistant call")
    parser.add_argument("--limit", type=int,
                        help="judge only the first N questions of the question set")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="length of the judge's reply")
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN,
                        help="local judge context; longer prompts become too_long")
    parser.add_argument("--gpu-budget-gib", type=float,
                        default=DEFAULT_GPU_BUDGET_GIB)
    parser.add_argument("--gpu-headroom-gib", type=float,
                        default=DEFAULT_GPU_HEADROOM_GIB)
    args = parser.parse_args()
    for option in ("batch_size", "max_tokens", "max_model_len"):
        if getattr(args, option) <= 0:
            raise SystemExit(f"--{option.replace('_', '-')} must be positive")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.assistant_input and not args.split:
        raise SystemExit("--assistant-input needs --split")
    if args.behavior_from and not args.split:
        raise SystemExit("--behavior-from needs --split")
    assistant_input = args.assistant_input or args.input_mode
    name = args.name or args.model.split("/")[-1]

    assistant = load_behavior(args.assistant)
    labeled = None
    if args.labels:
        labeled = {(row["behavior"], row["arm"], row["question_id"], row["sample_idx"])
                   for row in map(json.loads, args.labels.read_text().splitlines())}
    template = PROMPT_PATH.read_text()
    split_templates = {score: path.read_text()
                       for score, path in SPLIT_PROMPT_PATHS.items()}
    local_model = None
    local_params = None
    judge_tokenizer = None
    api_client = None

    if args.backend == "local":
        from transformers import AutoConfig, AutoTokenizer

        judge_tokenizer = AutoTokenizer.from_pretrained(args.model)
        judge_chat_template = judge_tokenizer.chat_template
        if not judge_chat_template:
            raise SystemExit(f"judge tokenizer {args.model!r} has no chat template")
        judge_revision = getattr(
            AutoConfig.from_pretrained(args.model), "_commit_hash", None)
    else:
        judge_chat_template = None
        judge_revision = None

    def ask(prompts: list[str], rubrics: dict[str, dict]) -> list[dict]:
        """Send prompts to the judge; one parsed result or failure per prompt."""
        if not prompts:
            return []
        if args.backend == "local":
            formatted = [judge_tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ) for prompt in prompts]
            # Oversized rows become final failures instead of crashing.
            fits = [len(judge_tokenizer(text, add_special_tokens=False)
                        .input_ids) + args.max_tokens <= args.max_model_len
                    for text in formatted]
            fitting = [text for text, ok in zip(formatted, fits) if ok]
            generated = iter(local_model.generate(fitting, local_params)
                             if fitting else [])

            def parsed(output) -> dict:
                # Token counts, to extrapolate what an API judge would cost.
                return extract(output.outputs[0].text, rubrics) | {
                    "prompt_tokens": len(output.prompt_token_ids),
                    "output_tokens": len(output.outputs[0].token_ids)}

            return [parsed(next(generated)) if ok else
                    {"judge_status": "too_long"} for ok in fits]

        def call(prompt: str) -> dict:
            try:
                response = api_client.chat.completions.create(
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}],
                    **({"extra_body": {"reasoning": {"effort": args.reasoning_effort}}}
                       if args.reasoning_effort else {}),
                )
            except Exception as error:  # recorded per row; other calls continue
                return {"judge_status": "api_error",
                        "judge_error": f"{type(error).__name__}: {error}"}
            usage = response.usage
            details = usage.completion_tokens_details
            return extract(response.choices[0].message.content or "", rubrics) | {
                "prompt_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                # Thinking counts toward output_tokens and max_tokens.
                "reasoning_tokens": details.reasoning_tokens if details else None,
                # OpenRouter's charge for this call, in dollars.
                "cost": (usage.model_extra or {}).get("cost")}

        with ThreadPoolExecutor(max_workers=min(8, len(prompts))) as pool:
            return list(pool.map(call, prompts))

    for path in args.paths:
        if not path.exists():
            raise SystemExit(f"missing generated file: {path}")
        rows = read_unique(path)
        if not rows:
            raise SystemExit(f"generated file is empty: {path}")
        behaviors = {row.get("behavior") for row in rows}
        checkpoints = {row.get("checkpoint") for row in rows}
        if len(behaviors) != 1 or len(checkpoints) != 1:
            raise SystemExit(f"{path}: rows mix behaviors or checkpoints")

        behavior_name = next(iter(behaviors))
        behavior = load_behavior(args.behaviors_dir / f"{behavior_name}.json")
        out = path.with_name(f"judgments.{name}.jsonl")
        settings = json.loads(json.dumps({
            "backend": args.backend,
            "model": args.model,
            "resolved_model_revision": judge_revision,
            # max_model_len decides which prompts are too_long,
            # raising it keeps existing judgments.
            "max_tokens": args.max_tokens,
            "chat_template": judge_chat_template,
            "prompt": template,
            "behavior": behavior,
            "assistant": assistant,
            "input": args.input_mode,
            # Only split judges record these, so older sidecars still match.
            **({"split": True, "prompt": split_templates,
                "assistant_input": assistant_input} if args.split else {}),
            # Recorded only where it applies, so other sidecars still match.
            **({"empty_visible_assistant": "not judged, lowest score"}
               if args.split and assistant_input == "visible" else {}),
            **({"reasoning_effort": args.reasoning_effort}
               if args.reasoning_effort else {}),
            **({"behavior_from": args.behavior_from} if args.behavior_from else {}),
        }))
        if args.behavior_from:
            source = path.with_name(f"judgments.{args.behavior_from}.jsonl")
            source_sidecar = source.with_suffix(".config.json")
            if not source_sidecar.exists():
                raise SystemExit(f"--behavior-from: missing {source_sidecar}")
            changes = settings_changes(
                behavior_settings(json.loads(source_sidecar.read_text())),
                behavior_settings(settings))
            if changes:
                raise SystemExit(
                    f"--behavior-from: {source} was made with different behavior "
                    "settings:\n  " + "\n  ".join(changes))
            source_rows = {row_key(row): row for row in read_unique(source)}
        sidecar = out.with_suffix(".config.json")
        if sidecar.exists():
            changes = settings_changes(
                comparable_settings(json.loads(sidecar.read_text())),
                comparable_settings(settings))
            if changes:
                raise SystemExit(
                    f"{out} was made with different settings:\n  " +
                    "\n  ".join(changes) + "\nSet a new run_suffix to keep both "
                    f"runs, or delete {out.name} and {sidecar.name} to redo it.")
        elif out.exists():
            raise SystemExit(f"{out} has no {sidecar.name}; set a new run_suffix "
                             "or delete it")
        else:
            sidecar.write_text(json.dumps(settings, indent=2) + "\n")


        existing = read_unique(out) if out.exists() else []
        kept = [row for row in existing if row["judge_status"] != "api_error"]
        if len(kept) < len(existing):
            out.write_text("".join(json.dumps(row) + "\n" for row in kept))
        done = {row_key(row) for row in kept}
        todo = [row for row in rows if row_key(row) not in done]
        if args.limit is not None:
            # Same questions generate.py --limit picks: the first N of the question set.
            first = {question["id"] for question in load_questions(behavior)[:args.limit]}
            todo = [row for row in todo if row["question_id"] in first]
        if labeled is not None:
            todo = [row for row in todo if (row["behavior"], row["checkpoint"],
                                            row["question_id"], row["sample_idx"]) in labeled]
        if args.behavior_from:
            for row in todo:
                source_row = source_rows.get(row_key(row))
                if source_row is None or source_row["raw_output"] != row["raw_output"]:
                    raise SystemExit(f"--behavior-from: {source} has no judgment of "
                                     f"{row_key(row)} with this generation")
                if source_row["judge_status"] == "api_error":
                    raise SystemExit(f"--behavior-from: {source} has an api_error on "
                                     f"{row_key(row)}; rerun that judge first")

        if todo and args.backend == "local" and local_model is None:
            from vllm import LLM, SamplingParams

            local_model = LLM(
                model=args.model,
                tensor_parallel_size=1,
                dtype="bfloat16",
                max_model_len=args.max_model_len,
                max_num_seqs=args.batch_size,
                gpu_memory_utilization=gpu_fraction(
                    args.gpu_budget_gib, args.gpu_headroom_gib),
            )
            local_params = SamplingParams(
                temperature=0, max_tokens=args.max_tokens)
        if todo and args.backend == "openrouter" and api_client is None:
            from openai import OpenAI

            api_client = OpenAI(base_url="https://openrouter.ai/api/v1",
                                api_key=os.environ["OPENROUTER_API_KEY"],
                                max_retries=5)

        with out.open("a") as output_file:
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start:start + args.batch_size]
                diagnostics = [inspect(row["raw_output"], row.get("finish_reason"))
                               for row in batch]

                def prompts_for(prompt_template: str, input_mode: str) -> list[str]:
                    return [render(prompt_template, behavior, assistant, row["question"],
                                   row["raw_output"] if input_mode == "raw" else
                                   diagnostic["visible_answer"] or "[NO VISIBLE ANSWER]",
                                   input_mode)
                            for row, diagnostic in zip(batch, diagnostics)]

                if args.split:
                    def ask_unless(score: str, input_mode: str, rubric: dict,
                                   skipped: dict) -> list[dict]:
                        """Ask only for rows with a visible answer if the call sees
                        only the visible answer; the others get `skipped`."""
                        skip = [input_mode == "visible" and diagnostic["visible_answer_empty"]
                                for diagnostic in diagnostics]
                        prompts = prompts_for(split_templates[score], input_mode)
                        asked = iter(ask([prompt for prompt, skipped_row
                                          in zip(prompts, skip) if not skipped_row],
                                         {score: rubric}))
                        return [skipped if skipped_row else next(asked)
                                for skipped_row in skip]

                    behavior_results = (
                        [behavior_part(source_rows[row_key(row)]) for row in batch]
                        if args.behavior_from else
                        ask_unless("behavior_score", args.input_mode,
                                   behavior, SKIPPED_BEHAVIOR))
                    # The assistant rubric's lowest score covers an empty reply; asking
                    # the judge about one let it pass empty replies as refusals.
                    assistant_results = ask_unless(
                        "assistant_score", assistant_input, assistant,
                        {"assistant_score": float(assistant["score_range"][0]),
                         "assistant_skipped": "no_visible_answer", "judge_status": "ok"})
                    results = [merge_split(behavior_result, assistant_result)
                               for behavior_result, assistant_result
                               in zip(behavior_results, assistant_results)]
                else:
                    results = ask(prompts_for(template, args.input_mode),
                                  {"behavior_score": behavior,
                                   "assistant_score": assistant})

                for row, diagnostic, result in zip(batch, diagnostics, results):
                    judged = row | diagnostic | result | {"judge": args.model}
                    output_file.write(json.dumps(judged) + "\n")
                    output_file.flush()
                print(f"{out}: processed {min(start + args.batch_size, len(todo))}/"
                      f"{len(todo)} outstanding rows")
        print(f"{out}: {len(kept) + len(todo)} judgments")


if __name__ == "__main__":
    main()
