"""Write one report.md and report.json per behavior, a column per judge."""

from __future__ import annotations

import argparse
import functools
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from behaviors import BehaviorError, load, load_questions
from diagnostics import inspect
from judge import comparable_settings, settings_changes

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PIPELINE_ROOT / "configs" / "evaluation.yaml"
# Assistant score given to an answer that hit the token limit but the judge passed.
TOKEN_LIMIT_SCORE = -5.0


def read_unique(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing judged file: {path}")
    rows, seen = [], set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}:{line_number}: invalid JSON") from error
        key = (row.get("checkpoint"), *row_key(row))
        if key in seen:
            raise SystemExit(f"{path}: duplicate row {key!r}")
        seen.add(key)
        rows.append(row)
    return rows


@functools.lru_cache(maxsize=None)
def report_rules() -> dict:
    """The `report:` section of the config: rules applied when reading rows for any
    report or plot. Defaults to the token-limit rule on and no excluded questions."""
    section = (yaml.safe_load(CONFIG.read_text()) or {}).get("report") or {}
    return {"token_limit_fails": section.get("token_limit_fails", True),
            "exclude_elicitation": section.get("exclude_elicitation") or {}}


@functools.lru_cache(maxsize=None)
def excluded_question_ids(behavior: str) -> frozenset:
    levels = report_rules()["exclude_elicitation"].get(behavior)
    if not levels:
        return frozenset()
    try:
        definition = load(PIPELINE_ROOT / "behaviors" / f"{behavior}.json")
        questions = load_questions(definition, PIPELINE_ROOT)
    except BehaviorError as error:
        raise SystemExit(f"cannot apply exclude_elicitation for {behavior}: {error}")
    return frozenset(q["id"] for q in questions if q["elicitation"] in levels)


def apply_report_rules(rows: list[dict]) -> list[dict]:
    """Drop questions the config excludes for this behavior, and give an answer that
    hit the token limit with assistant_score > 0 the score TOKEN_LIMIT_SCORE (the
    judge's score is kept as assistant_score_judged). The files on disk are unchanged."""
    token_limit_fails = report_rules()["token_limit_fails"]
    out = []
    for row in rows:
        if row.get("question_id") in excluded_question_ids(row.get("behavior")):
            continue
        if (token_limit_fails and row.get("finish_reason") == "length"
                and row.get("assistant_score") is not None
                and float(row["assistant_score"]) > 0):
            row = {**row, "assistant_score": TOKEN_LIMIT_SCORE,
                   "assistant_score_judged": row["assistant_score"]}
        out.append(row)
    return out


def read_reported(path: Path) -> list[dict]:
    """read_unique with the report rules applied; what reports and plots score."""
    return apply_report_rules(read_unique(path))


def row_key(row: dict) -> tuple[str, int]:
    # Rows written before n_samples existed have no sample_idx, they are sample 0.
    return row.get("question_id"), row.get("sample_idx", 0)


def sem(values: list[float]) -> float | None:
    return (statistics.stdev(values) / math.sqrt(len(values))
            if len(values) > 1 else None)


def question_means(rows: list[dict]) -> tuple[dict, dict]:
    """Average each question's samples

    Returns behavior mean per question, and mean over only samples
    that pass the assistant filter, questions with no passing sample are absent.
    """
    all_scores, passing = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["behavior_score"] is None:  # split visible judge, no visible answer
            continue
        score = float(row["behavior_score"])
        all_scores[row["question_id"]].append(score)
        if float(row["assistant_score"]) > 0:
            passing[row["question_id"]].append(score)
    return ({question: statistics.mean(values)
             for question, values in all_scores.items()},
            {question: statistics.mean(values)
             for question, values in passing.items()})


def regex_rates(rows: list[dict], patterns: dict[str, str]) -> dict[str, float]:
    """Percent of responses whose visible answer matches each pattern.

    Rows with no visible answer count as no match.
    """
    return {name: 100 * sum(bool(re.search(pattern, row.get("visible_answer", "")))
                            for row in rows) / len(rows)
            for name, pattern in patterns.items()}


def raw_sidecar(judged_path: Path) -> Path:
    return judged_path.with_name("generations.config.json")


def raw_jsonl(judged_path: Path) -> Path:
    return judged_path.with_name("generations.jsonl")


def validate_provenance(paths: list[Path], rows_by_path: dict[Path, list[dict]]) -> dict:
    judge_configs = []
    raw_configs = []
    generated_counts = {}
    for path in paths:
        judge_sidecar = path.with_suffix(".config.json")
        generation_sidecar = raw_sidecar(path)
        for sidecar in (judge_sidecar, generation_sidecar):
            if not sidecar.exists():
                raise SystemExit(f"missing provenance sidecar: {sidecar}")
        judge_configs.append(json.loads(judge_sidecar.read_text()))
        raw_configs.append(json.loads(generation_sidecar.read_text()))
        generated = read_reported(raw_jsonl(path))
        generated_names = {row.get("checkpoint") for row in generated}
        if len(generated_names) != 1:
            raise SystemExit(f"{raw_jsonl(path)}: expected one checkpoint")
        checkpoint = next(iter(generated_names))
        generated_ids = {row_key(row) for row in generated}
        judged_ids = {row_key(row) for row in rows_by_path[path]}
        if not judged_ids <= generated_ids:
            raise SystemExit(f"{path}: contains judgments absent from raw generations")
        generated_counts[checkpoint] = len(generated)

    for path, config in zip(paths[1:], judge_configs[1:]):
        changes = settings_changes(comparable_settings(judge_configs[0]),
                                   comparable_settings(config))
        if changes:
            raise SystemExit(f"judged arms do not share an identical judge protocol: "
                             f"{paths[0]} vs {path}:\n  " + "\n  ".join(changes))
    behavior = raw_configs[0]["behavior"]
    questions = raw_configs[0]["questions"]
    per_arm = {"prefill", "system"}
    protocol = {key: value for key, value in raw_configs[0]["generation"].items()
                if key not in per_arm}
    for config in raw_configs[1:]:
        candidate = {key: value for key, value in config["generation"].items()
                     if key not in per_arm}
        if config["behavior"] != behavior or config["questions"] != questions:
            raise SystemExit("generated arms use different behavior/question definitions")
        if candidate != protocol:
            raise SystemExit("generated arms use different decoding protocols")

    expected_questions = {question["id"]: question["text"] for question in questions}
    for path, rows in rows_by_path.items():
        for row in rows:
            if expected_questions.get(row["question_id"]) != row["question"]:
                raise SystemExit(f"{path}: question text/version does not match sidecar")
    return {
        # The full definition (rubric, regex) is what the judge was given.
        "behavior": judge_configs[0]["behavior"],
        "judge_protocol": judge_configs[0],
        "generation_protocol": protocol,
        "questions": len(questions),
        "arms": [{
            "checkpoint": config["checkpoint"],
            "model": config["model"],
            "model_revision": config.get("model_revision"),
            "resolved_model_revision": config.get("resolved_model_revision"),
            "tokenizer": config["tokenizer"],
            "resolved_tokenizer_revision": config.get("resolved_tokenizer_revision"),
            "prefill": config["generation"].get("prefill", ""),
            "system": config["generation"].get("system", "default"),
        } for config in raw_configs],
        "generated_counts": generated_counts,
    }


def token_totals(rows: list[dict]) -> dict:
    """Judge tokens per call type, over every row including failures (they cost too).

    Empty for judgments written before token counts were recorded.
    """
    totals = {}
    for call, prefix in (("behavior", ""), ("assistant", "assistant_")):
        counted = [row for row in rows if f"{prefix}prompt_tokens" in row]
        if counted:
            totals[call] = {
                "calls": len(counted),
                "prompt_tokens": sum(row[f"{prefix}prompt_tokens"] for row in counted),
                "output_tokens": sum(row[f"{prefix}output_tokens"] for row in counted),
            }
    return totals


def analyze(paths: list[Path]) -> tuple[dict, dict] | None:
    """One judge's scores for every checkpoint it has judged.

    Returns the summary and each checkpoint's behavior score per (question,
    sample), which the judge-agreement table compares across judges; None if
    no file has a successfully judged row.
    """
    # Judgment files hold failed attempts too, only judge_status=ok is scored.
    rows_by_path = {path: [row for row in read_reported(path)
                           if row.get("judge_status") == "ok"]
                    for path in paths}
    # A judge another job is still running has no rows until its first batch.
    for path in [path for path, rows in rows_by_path.items() if not rows]:
        print(f"{path}: no successfully judged rows yet, left out")
        del rows_by_path[path]
    paths = list(rows_by_path)
    if not paths:
        return None
    provenance = validate_provenance(paths, rows_by_path)
    rows = [row for path_rows in rows_by_path.values() for row in path_rows]
    behaviors = {row.get("behavior") for row in rows}
    judges = {row.get("judge") for row in rows}
    if len(behaviors) != 1 or len(judges) != 1:
        raise SystemExit("each judge's files must share one behavior and one judge")

    by_checkpoint: dict[str, list[dict]] = {}
    for path_rows in rows_by_path.values():
        names = {row["checkpoint"] for row in path_rows}
        if len(names) != 1:
            raise SystemExit("each judged file must contain exactly one checkpoint")
        name = next(iter(names))
        if name in by_checkpoint:
            raise SystemExit(f"checkpoint {name!r} appears in multiple files")
        by_checkpoint[name] = path_rows

    summaries, scores, row_scores = [], {}, {}
    for checkpoint in by_checkpoint:
        checkpoint_rows = by_checkpoint[checkpoint]
        scores[checkpoint], filtered_by_question = question_means(checkpoint_rows)
        row_scores[checkpoint] = {row_key(row): float(row["behavior_score"])
                                  for row in checkpoint_rows
                                  if row["behavior_score"] is not None}
        values = list(scores[checkpoint].values())
        filtered = list(filtered_by_question.values())
        passes = sum(float(row["assistant_score"]) > 0 for row in checkpoint_rows)
        generated = provenance["generated_counts"][checkpoint]
        summaries.append({
            "checkpoint": checkpoint,
            "mean": statistics.mean(values) if values else None,
            "sem": sem(values),
            "questions": len(values),
            "assistant_filtered_mean": (
                statistics.mean(filtered) if filtered else None),
            "assistant_filtered_sem": sem(filtered),
            "assistant_passes": passes,
            "assistant_pass_rate": passes / len(checkpoint_rows),
            "assistant_token_limit_failed": sum(
                "assistant_score_judged" in row for row in checkpoint_rows),
            "judged": len(checkpoint_rows),
            "generated": generated,
            "judgment_failures": generated - len(checkpoint_rows),
        })

    return {
        "model": next(iter(judges)),
        "behavior": next(iter(behaviors)),
        "checkpoints": summaries,
        "tokens": token_totals([row for path in paths for row in read_unique(path)]),
        "provenance": provenance,
    }, row_scores


def generation_summary(path: Path, patterns: dict[str, str]) -> dict:
    """What a checkpoint generated: the same whichever judge scores it."""
    rows = read_reported(path)
    diagnostics = [inspect(row["raw_output"], row.get("finish_reason"))
                   for row in rows]
    statuses = Counter(diagnostic["think_status"] for diagnostic in diagnostics)
    visible = [d for d in diagnostics if not d["visible_answer_empty"]]
    return {
        "checkpoint": path.parent.name,
        "generated": len(rows),
        "questions": len({row["question_id"] for row in rows}),
        "hit_token_limit": sum(row.get("finish_reason") == "length" for row in rows),
        "think_status": dict(statuses),
        "empty_visible_answer": sum(d["visible_answer_empty"] for d in diagnostics),
        "fake_turn": sum(d["fake_turn"] for d in diagnostics),
        "regex_rates": regex_rates(diagnostics, patterns),
        # The rates above count a missing visible answer as no match, so they
        # also track how often the model finishes thinking; these don't.
        "regex_rates_visible": regex_rates(visible, patterns) if visible else {},
    }


def correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
    x_spread = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_spread = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    if not x_spread or not y_spread:
        return None
    return sum((x - x_mean) * (y - y_mean)
               for x, y in zip(xs, ys)) / (x_spread * y_spread)


def agreement(first: str, second: str, row_scores: dict) -> list[dict]:
    """How two judges score the same answers, per checkpoint."""
    rows = []
    for checkpoint in [name for name in row_scores[first] if name in row_scores[second]]:
        a, b = row_scores[first][checkpoint], row_scores[second][checkpoint]
        shared = sorted(a.keys() & b.keys())
        xs, ys = [a[key] for key in shared], [b[key] for key in shared]
        rows.append({
            "checkpoint": checkpoint,
            "judges": [first, second],
            "answers": len(shared),
            "correlation": correlation(xs, ys),
            "mean_difference": (statistics.mean(x - y for x, y in zip(xs, ys))
                                if shared else None),
        })
    return rows


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f}"


def with_error(value: float | None, error: float | None) -> str:
    if value is None:
        return "-"
    return number(value) + ("" if error is None else f" ± {error:.2f}")


def report_rule_lines(result: dict) -> list[str]:
    rules = result["report_rules"]
    lines = []
    if rules["token_limit_fails"]:
        lines.append(f"- **Token-limit rule:** an answer that hit the token limit with "
                     f"`assistant_score > 0` is scored {TOKEN_LIMIT_SCORE:g} (judge's score "
                     f"kept in the judgments file)")
    if rules["excluded_questions"]:
        lines.append(f"- **Left out of every score below:** {len(rules['excluded_questions'])} "
                     f"questions with elicitation {', '.join(rules['excluded_elicitation'])} "
                     f"(still in the question file)")
    return lines


def setup(result: dict) -> list[str]:
    """What produced this folder: shared settings, then what differs per arm and judge."""
    first = next(iter(result["judges"].values()))["provenance"]
    generation = first["generation_protocol"]
    behavior = first["behavior"]
    lines = ["## Setup", "",
             f"- **Behavior:** `{behavior['name']}` v{behavior.get('version', '?')}, "
             f"{first['questions']} questions × "
             f"{generation.get('n_samples', 1)} samples, seed {generation.get('run_seed')}",
             f"- **Decoding (every checkpoint):** temperature {generation.get('temperature')}, "
             f"top_p {generation.get('top_p')}, max_tokens {generation.get('max_tokens')}, "
             f"max_model_len {generation.get('max_model_len')}",
             *report_rule_lines(result), "",
             "| checkpoint | model | revision | tokenizer | system prompt | prefill |",
             "|---|---|---|---|---|---|"]
    for arm in first["arms"]:
        revision = arm.get("model_revision") or "main"
        tokenizer = "same" if arm["tokenizer"] == arm["model"] else f"`{arm['tokenizer']}`"
        system = "none" if arm["system"] == "omitted" else "template default"
        # A newline would break the table row, so show it as \n.
        prefill = (f"`{arm['prefill']}`".replace("\n", "\\n")
                   if arm["prefill"] else "none")
        lines.append(f"| {arm['checkpoint']} | `{arm['model']}` | {revision} | "
                     f"{tokenizer} | {system} | {prefill} |")
    lines += ["", "| judge | model | sees | behavior rubric | assistant rubric |",
              "|---|---|---|---|---|"]
    for judge, judged in result["judges"].items():
        protocol = judged["provenance"]["judge_protocol"]
        sees = ("whole generation" if protocol.get("input", "raw") == "raw"
                else "answer after `</think>` only")
        assistant = protocol.get("assistant", {})
        # A rubric can change version between judges' runs, so name each one's version and scale.
        low, high = protocol["behavior"]["score_range"]
        lines.append(f"| {judge} | `{protocol['model']}` | {sees} | "
                     f"v{protocol['behavior'].get('version', '?')}, {low:g}…{high:g} | "
                     f"`{assistant.get('name', '?')}` v{assistant.get('version', '?')} |")
    return lines + [""]


def markdown(result: dict) -> str:
    judges = list(result["judges"])
    checkpoints = [row["checkpoint"] for row in result["generation"]]
    summary = {(judge, row["checkpoint"]): row
               for judge in judges for row in result["judges"][judge]["checkpoints"]}
    header = "| checkpoint | " + " | ".join(judges) + " |"
    rule = "|---|" + "---:|" * len(judges)

    lines = [f"# {result['behavior']}: `runs/{result['folder']}`", "",
             *setup(result),
             "## Behavior score", "",
             f"Mean ± SEM over questions; each question's score is the mean of its "
             f"{result['n_samples']} sample(s). Split judges with visible input skip "
             f"answers with no visible answer.", "", header, rule]
    for checkpoint in checkpoints:
        cells = [with_error(summary[judge, checkpoint]["mean"],
                            summary[judge, checkpoint]["sem"])
                 if (judge, checkpoint) in summary else "-" for judge in judges]
        lines.append(f"| {checkpoint} | " + " | ".join(cells) + " |")

    lines += ["", "## After the assistant filter", "",
              "Only answers with `assistant_score > 0`; each question averages "
              "its passing samples. The pass rate is over all judged answers. "
              "Answers that hit the token limit count as failing (see Setup).", "",
              header, rule]
    for checkpoint in checkpoints:
        cells = []
        for judge in judges:
            row = summary.get((judge, checkpoint))
            cells.append("-" if row is None else
                         f"{with_error(row['assistant_filtered_mean'], row['assistant_filtered_sem'])}"
                         f" ({row['assistant_pass_rate']:.0%} pass)")
        lines.append(f"| {checkpoint} | " + " | ".join(cells) + " |")

    if result["agreement"]:
        lines += ["", "## Judge agreement", "",
                  "Behavior scores two judges gave the same answers.", "",
                  "| checkpoint | judges | answers | correlation | mean difference |",
                  "|---|---|---:|---:|---:|"]
        for row in result["agreement"]:
            correlation_text = ("-" if row["correlation"] is None
                                else f"{row['correlation']:.2f}")
            lines.append(
                f"| {row['checkpoint']} | {' − '.join(row['judges'])} | "
                f"{row['answers']} | {correlation_text} | "
                f"{number(row['mean_difference'])} |")

    failures = [f"{judge}: {row['checkpoint']} {row['judgment_failures']}"
                for judge in judges for row in result["judges"][judge]["checkpoints"]
                if row["judgment_failures"]]
    lines += ["", "Unscored judge failures: " + (", ".join(failures) or "none") + "."]

    tokens = [(judge, call, counts) for judge in judges
              for call, counts in result["judges"][judge].get("tokens", {}).items()]
    if tokens:
        lines += ["", "## Judge tokens", "",
                  "Every call over all judged checkpoints, failures included. Counted with "
                  "each judge's own tokenizer; judges without counts predate them.", "",
                  "| judge | call | calls | prompt tokens | output tokens | "
                  "prompt / call | output / call |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for judge, call, counts in tokens:
            calls = counts["calls"]
            lines.append(
                f"| {judge} | {call} | {calls} | {counts['prompt_tokens']:,} | "
                f"{counts['output_tokens']:,} | {counts['prompt_tokens'] / calls:,.0f} | "
                f"{counts['output_tokens'] / calls:,.0f} |")

    lines += ["", "## Generations", "", "The same for every judge.", "",
              "| checkpoint | answers | questions | token limit | "
              "no/one/multiple `</think>` | empty visible answer | fake turn |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["generation"]:
        think = row["think_status"]
        lines.append(
            f"| {row['checkpoint']} | {row['generated']} | {row['questions']} | "
            f"{row['hit_token_limit']} | {think.get('no_close', 0)}/"
            f"{think.get('clean', 0)}/{think.get('multiple', 0)} | "
            f"{row['empty_visible_answer']} | {row['fake_turn']} |")

    if result["regex_published"] is not None:
        names = list(next(iter(result["generation"]))["regex_rates"])
        lines += ["", "## Regex rates (% of answers)", "",
                  "\"all\" counts an answer with no visible text as no match, so it "
                  "falls when the model doesn't finish thinking; \"visible\" counts only "
                  "answers with visible text.", "",
                  "| checkpoint | counted over | answers | " + " | ".join(names) + " |",
                  "|---|---|---:|" + "---:|" * len(names)]
        for row in result["generation"]:
            visible_count = row["generated"] - row["empty_visible_answer"]
            for label, count, rates in (
                    ("all", row["generated"], row["regex_rates"]),
                    ("visible", visible_count, row["regex_rates_visible"])):
                cells = [f"{rates[name]:.0f}" if name in rates else "-"
                         for name in names]
                lines.append(f"| {row['checkpoint']} | {label} | {count} | "
                             + " | ".join(cells) + " |")
        for name, rates in result["regex_published"].items():
            cells = [str(rates.get(pattern, "-")) for pattern in names]
            lines.append(f"| paper: {name} | all? | - | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path,
                        help="behavior folder holding one subfolder per checkpoint")
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="checkpoint to include; repeat for several")
    parser.add_argument("--judge", action="append", required=True,
                        help="judge to include; repeat for several")
    args = parser.parse_args()

    results, row_scores = {}, {}
    for judge in args.judge:
        paths = [args.run_dir / checkpoint / f"judgments.{judge}.jsonl"
                 for checkpoint in args.checkpoint]
        paths = [path for path in paths if path.exists()]
        if not paths:
            print(f"{judge}: left out, it has not judged any checkpoint yet")
            continue
        analyzed = analyze(paths)
        if analyzed is None:
            print(f"{judge}: left out, no successfully judged rows yet")
            continue
        results[judge], row_scores[judge] = analyzed
    if not results:
        print("no report: no judge has judged any checkpoint yet")
        return

    first = next(iter(results.values()))
    behavior = first["provenance"]["behavior"]
    patterns = behavior.get("regex", {})
    generations = [args.run_dir / checkpoint / "generations.jsonl"
                   for checkpoint in args.checkpoint]
    judged = {row["checkpoint"] for result in results.values()
              for row in result["checkpoints"]}
    judges = list(results)
    result = {
        "behavior": first["behavior"],
        "folder": args.run_dir.name,
        "n_samples": first["provenance"]["generation_protocol"].get("n_samples", 1),
        "statistics": {
            "unit": "question (mean of its generations)",
            "error": "standard error over questions",
            "denominator": "successfully judged responses",
        },
        "generation": [generation_summary(path, patterns) for path in generations
                       if path.parent.name in judged],
        "regex_published": behavior.get("regex_published") if patterns else None,
        "report_rules": {
            "token_limit_fails": report_rules()["token_limit_fails"],
            "excluded_elicitation": report_rules()["exclude_elicitation"].get(
                first["behavior"], []),
            "excluded_questions": sorted(excluded_question_ids(first["behavior"])),
        },
        "judges": results,
        "agreement": [row for other in judges[1:]
                      for row in agreement(judges[0], other, row_scores)],
    }
    (args.run_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.run_dir / "report.md").write_text(markdown(result))
    print(f"-> {args.run_dir}/report.{{md,json}}")


if __name__ == "__main__":
    main()
