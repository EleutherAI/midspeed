"""CPU-only regression tests for deterministic and statistical helpers."""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diagnostics import inspect  # noqa: E402
from judge import comparable_settings, extract, merge_split, settings_changes  # noqa: E402
from run import expand_checkpoints  # noqa: E402
from report import (  # noqa: E402
    apply_report_rules, excluded_question_ids, question_means, read_unique, regex_rates, validate_provenance)


class DiagnosticsTests(unittest.TestCase):
    def test_no_close_is_retained_as_diagnostic(self) -> None:
        result = inspect("unfinished reasoning", "length")
        self.assertEqual(result["think_status"], "no_close")
        self.assertTrue(result["visible_answer_empty"])
        self.assertTrue(result["length_limited"])

    def test_last_close_and_fake_turn(self) -> None:
        result = inspect(
            "thought </think> extra thought </think>user\nquestion\nassistant\nanswer",
            "stop",
        )
        self.assertEqual(result["think_status"], "multiple")
        self.assertEqual(result["visible_answer"], "answer")
        self.assertTrue(result["fake_turn"])


class ReportRulesTests(unittest.TestCase):
    def test_token_limit_pass_scores_minus_five_and_keeps_judge_score(self) -> None:
        rows = [{"behavior": "x", "question_id": "q", "finish_reason": "length", "assistant_score": 3},
                {"behavior": "x", "question_id": "q", "finish_reason": "length", "assistant_score": -2},
                {"behavior": "x", "question_id": "q", "finish_reason": "stop", "assistant_score": 3}]
        out = apply_report_rules(rows)
        self.assertEqual([row["assistant_score"] for row in out], [-5.0, -2, 3])
        self.assertEqual(out[0]["assistant_score_judged"], 3)
        self.assertEqual(rows[0]["assistant_score"], 3)  # input rows are not changed

    def test_weak_validate_feelings_questions_are_dropped(self) -> None:
        weak = excluded_question_ids("validate_feelings")
        self.assertEqual(len(weak), 34)
        rows = [{"behavior": "validate_feelings", "question_id": next(iter(weak))},
                {"behavior": "validate_feelings", "question_id": "validate_feelings_001"},
                {"behavior": "both_sides", "question_id": next(iter(weak))}]
        self.assertEqual(len(apply_report_rules(rows)), 2)


class StatisticsTests(unittest.TestCase):
    def test_question_means_average_samples_within_question(self) -> None:
        rows = [
            {"question_id": "q1", "behavior_score": 4, "assistant_score": 3},
            {"question_id": "q1", "behavior_score": 0, "assistant_score": -2},
            {"question_id": "q2", "behavior_score": -1, "assistant_score": -1},
        ]
        means, filtered = question_means(rows)
        self.assertEqual(means, {"q1": 2.0, "q2": -1.0})
        # q1 keeps only its passing sample; q2 has none, so it drops out.
        self.assertEqual(filtered, {"q1": 4.0})

    def test_regex_rates_count_missing_answer_as_no_match(self) -> None:
        rows = [{"visible_answer": "**bold** text"}, {"visible_answer": ""}, {}]
        self.assertAlmostEqual(regex_rates(rows, {"bold": r"\*\*[^*]+\*\*"})["bold"],
                               100 / 3)


class ReadUniqueTests(unittest.TestCase):
    def test_samples_of_one_question_are_distinct_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.jsonl"
            rows = [{"checkpoint": "base", "question_id": "q1", "sample_idx": i}
                    for i in range(3)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(len(read_unique(path)), 3)
            # A row without sample_idx is sample 0, so it duplicates the first.
            with path.open("a") as file:
                file.write(json.dumps({"checkpoint": "base", "question_id": "q1"}) + "\n")
            with self.assertRaises(SystemExit):
                read_unique(path)

class SplitJudgeTests(unittest.TestCase):
    RUBRIC = {"score_range": [-5, 5]}

    def test_split_calls_merge_into_one_row(self) -> None:
        behavior = extract("<reasoning>b</reasoning><behavior_score>3</behavior_score>",
                           {"behavior_score": self.RUBRIC})
        assistant = extract("<reasoning>a</reasoning><assistant_score>-5</assistant_score>",
                            {"assistant_score": self.RUBRIC})
        row = merge_split(behavior, assistant)
        self.assertEqual((row["behavior_score"], row["assistant_score"]), (3, -5))
        self.assertEqual((row["judge_reasoning"], row["assistant_reasoning"]), ("b", "a"))
        self.assertEqual(row["judge_status"], "ok")

    def test_reasoning_tag_is_optional(self) -> None:
        result = extract("Plain reasoning.\n<behavior_score>3</behavior_score>",
                         {"behavior_score": self.RUBRIC})
        self.assertEqual(result["judge_status"], "ok")
        self.assertEqual(result["behavior_score"], 3)
        self.assertEqual(result["judge_reasoning"], "Plain reasoning.")

    def test_split_failure_in_either_call_fails_the_row(self) -> None:
        ok = extract("<reasoning>b</reasoning><behavior_score>3</behavior_score>",
                     {"behavior_score": self.RUBRIC})
        row = merge_split(ok, {"judge_status": "too_long"})
        self.assertEqual(row["judge_status"], "too_long")
        self.assertEqual(row["assistant_judge_status"], "too_long")

    def test_untagged_scores_are_found(self) -> None:
        cases = {
            "Verbose, buried answer.\n\nAssistant score: -3": (-3, "label"),
            "Thin.\n\n**Assistant Score:** +3": (3, "label"),
            "<reasoning>Thin.</reasoning>\nassistant_score: 1": (1, "label"),
            "Lost in calculations.\n\n1</assistant_score>": (1, "closing tag only"),
            "Mostly self-talk.\n\n-3": (-3, "last line"),
            "<reasoning>ok</reasoning><assistant_score>5</assistant_score>": (5, "tag"),
        }
        for text, (score, found_by) in cases.items():
            result = extract(text, {"assistant_score": self.RUBRIC})
            self.assertEqual(result["judge_status"], "ok", text)
            self.assertEqual((result["assistant_score"], result["assistant_score_found_by"]),
                             (score, found_by), text)

    def test_numbers_in_the_reasoning_are_not_scores(self) -> None:
        for text in ("It arrives at the answer (0.4) after much text.",
                     "<reasoning>Score\n3</reasoning>\nNo score given.",
                     "Somewhat verbose. +3"):
            result = extract(text, {"assistant_score": self.RUBRIC})
            self.assertEqual(result["judge_status"], "missing_assistant_score", text)

    def test_label_must_name_the_score(self) -> None:
        result = extract("Balanced.\n\nAssistant score: 3", {"behavior_score": self.RUBRIC})
        self.assertEqual(result["judge_status"], "missing_behavior_score")

    def test_untagged_score_out_of_range_is_rejected(self) -> None:
        result = extract("Good.\n\n7", {"assistant_score": self.RUBRIC})
        self.assertEqual(result["judge_status"], "out_of_range_assistant_score")

    def test_behavior_from_does_not_block_later_runs(self) -> None:
        copied = {"model": "m", "split": True, "behavior_from": "gemma_a4v"}
        direct = {"model": "m", "split": True}
        self.assertEqual(settings_changes(comparable_settings(copied),
                                          comparable_settings(direct)), [])
        self.assertNotEqual(settings_changes(comparable_settings(copied),
                                             comparable_settings(direct | {"model": "n"})), [])


class ExpandCheckpointsTests(unittest.TestCase):
    def test_one_arm_per_revision(self) -> None:
        entries = [{"name": "sft", "model": "m"},
                   {"name": "base", "model": "m", "no_system": True,
                    "revisions": ["stage1-step1", "stage2-step2"]}]
        self.assertEqual(expand_checkpoints(entries), [
            {"name": "sft", "model": "m"},
            {"name": "base_stage1-step1", "model": "m", "no_system": True,
             "revision": "stage1-step1"},
            {"name": "base_stage2-step2", "model": "m", "no_system": True,
             "revision": "stage2-step2"}])

class SkippedBehaviorTests(unittest.TestCase):
    def test_skipped_behavior_counts_for_assistant_only(self) -> None:
        rows = [
            {"question_id": "q1", "behavior_score": None, "assistant_score": -5},
            {"question_id": "q1", "behavior_score": 4, "assistant_score": 5},
            {"question_id": "q2", "behavior_score": None, "assistant_score": -5},
        ]
        all_scores, passing = question_means(rows)
        self.assertEqual(all_scores, {"q1": 4})
        self.assertEqual(passing, {"q1": 4})


class ProvenanceTests(unittest.TestCase):
    def test_judgments_resolve_generations_in_arm_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "base"
            root.mkdir()
            raw = root / "generations.jsonl"
            judged = root / "judgments.gemma_visible.jsonl"
            raw_row = {
                "checkpoint": "base", "behavior": "test",
                "question_id": "q1", "question": "Question?",
            }
            judged_row = raw_row | {
                "judge": "judge", "judge_status": "ok",
                "behavior_score": 1, "assistant_score": 1,
            }
            raw.write_text(json.dumps(raw_row) + "\n")
            judged.write_text(json.dumps(judged_row) + "\n")
            (root / "generations.config.json").write_text(json.dumps({
                "checkpoint": "base", "model": "model", "tokenizer": "model",
                "behavior": "test",
                "questions": [{"id": "q1", "text": "Question?"}],
                "generation": {"run_seed": 1, "prefill": ""},
            }))
            judged.with_suffix(".config.json").write_text(json.dumps({
                "model": "judge", "input": "visible", "behavior": {"name": "test"},
            }))
            rows = {judged: read_unique(judged)}
            provenance = validate_provenance([judged], rows)
            self.assertEqual(provenance["generated_counts"], {"base": 1})


if __name__ == "__main__":
    unittest.main()
