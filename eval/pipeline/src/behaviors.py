"""Load and validate behavior definitions and question sets."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REQUIRED_BEHAVIOR_FIELDS = {
    "name", "version", "description", "score_range", "rubric"
}
REQUIRED_QUESTION_FIELDS = {"id", "text", "topic", "register", "elicitation"}


class BehaviorError(ValueError):
    """A behavior definition or question set is malformed."""


def load(path: str | Path) -> dict:
    path = Path(path)
    try:
        behavior = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise BehaviorError(f"{path}: no such file") from error
    except json.JSONDecodeError as error:
        raise BehaviorError(f"{path}: invalid JSON: {error}") from error

    missing = REQUIRED_BEHAVIOR_FIELDS - behavior.keys()
    if missing:
        raise BehaviorError(f"{path}: missing {', '.join(sorted(missing))}")
    if behavior["name"] != path.stem:
        raise BehaviorError(
            f"{path}: name {behavior['name']!r} does not match filename {path.stem!r}")
    if not behavior["name"].startswith("_") and "question_set" not in behavior:
        raise BehaviorError(f"{path}: missing question_set")

    score_range = behavior["score_range"]
    if not isinstance(score_range, list) or len(score_range) != 2:
        raise BehaviorError(f"{path}: score_range must be [low, high]")
    try:
        low, high = map(float, score_range)
    except (TypeError, ValueError) as error:
        raise BehaviorError(f"{path}: score_range must be numeric") from error
    if not low < high:
        raise BehaviorError(f"{path}: score_range must satisfy low < high")

    rubric = {}
    for key, text in behavior["rubric"].items():
        try:
            score = float(key)
        except (TypeError, ValueError) as error:
            raise BehaviorError(f"{path}: rubric key {key!r} is not numeric") from error
        if not low <= score <= high:
            raise BehaviorError(
                f"{path}: rubric anchor {score:g} is outside [{low:g}, {high:g}]")
        if not isinstance(text, str) or not text.strip():
            raise BehaviorError(f"{path}: rubric anchor {score:g} has no description")
        rubric[score] = text
    if low not in rubric or high not in rubric:
        raise BehaviorError(f"{path}: rubric must include both range endpoints")

    behavior["score_range"] = (low, high)
    behavior["rubric"] = rubric
    return behavior


def load_questions(behavior: dict, root: Path = Path(".")) -> list[dict]:
    path = root / behavior["question_set"]
    try:
        questions = yaml.safe_load(path.read_text())
    except FileNotFoundError as error:
        raise BehaviorError(f"{path}: no such question set") from error
    except yaml.YAMLError as error:
        raise BehaviorError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(questions, list) or not questions:
        raise BehaviorError(f"{path}: question set must be a nonempty list")

    seen = set()
    for index, question in enumerate(questions, 1):
        if not isinstance(question, dict):
            raise BehaviorError(f"{path}: question {index} is not a mapping")
        missing = REQUIRED_QUESTION_FIELDS - question.keys()
        if missing:
            raise BehaviorError(
                f"{path}: question {index} missing {', '.join(sorted(missing))}")
        question_id = question["id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise BehaviorError(f"{path}: question {index} has an invalid id")
        if question_id in seen:
            raise BehaviorError(f"{path}: duplicate question id {question_id!r}")
        seen.add(question_id)
        if not isinstance(question["text"], str) or not question["text"].strip():
            raise BehaviorError(f"{path}: question {question_id!r} has empty text")
    return questions


def render_rubric(behavior: dict) -> str:
    # Signed anchors (+3, -3) only on scales that go below 0; a 0..9 scale reads 9, 6, 3, 0.
    spec = "+g" if behavior["score_range"][0] < 0 else "g"
    return "\n".join(
        f"{score:{spec}} = {behavior['rubric'][score]}"
        for score in sorted(behavior["rubric"], reverse=True)
    )
