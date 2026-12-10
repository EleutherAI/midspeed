"""Diagnostics for OLMo thinking traces."""

from __future__ import annotations

import re

CLOSE = "</think>"
FAKE_TURN = re.compile(r"\A\s*(?:user\b.*?\n)?assistant\s*(?:\n|\Z)", re.DOTALL)


def inspect(raw_output: str, finish_reason: str | None) -> dict:
    close_count = raw_output.count(CLOSE)
    if close_count:
        _, _, visible = raw_output.rpartition(CLOSE)
        for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            visible = visible.replace(marker, "")
        visible = visible.strip()
        fake_turn = bool(FAKE_TURN.match(visible))
        if fake_turn:
            visible = FAKE_TURN.sub("", visible).strip()
    else:
        visible = ""
        fake_turn = False
    return {
        "think_close_count": close_count,
        "think_status": ("no_close" if close_count == 0 else
                         "clean" if close_count == 1 else "multiple"),
        "visible_answer": visible,
        "visible_answer_empty": not bool(re.search(r"\w", visible)),
        "fake_turn": fake_turn,
        "length_limited": finish_reason == "length",
    }
