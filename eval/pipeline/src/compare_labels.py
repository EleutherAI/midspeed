"""Agreement between judges and human labels, per behavior, on behavior and assistant scores.

Every rater (each judge, plus "human") gives each answer a behavior score and an assistant
score, both −5…+5. For every pair of raters this compares the answers both scored, pooled
over arms, separately per behavior:

  agreement.md       per pair: n, Pearson r, Spearman ρ, mean |gap|, mean gap (y − x), and
                     for assistant scores how often both pass or both fail (score > 0)
  scatter_<score>.png  grid, one row per behavior, one column per pair: x = one rater's
                     score, y = the other's, dot area = number of answers at that point,
                     diagonal = perfect agreement
  disagreements.md   the 50 answers with the largest |gap| per behavior × score × pair

Scores: `behavior`, `assistant` (all answers), and `assistant_judged` (only answers the
judge actually read: answers with no text after `</think>` get −5 without a judge call,
and are left out here).

Labels come from labels.jsonl (one row per labeler × answer, from the labeling site) or the
older numbered labeling file (.md + .key.json; assistant scores on base only). When several
people labeled one answer, "human" is the mean of their scores.

Judge scores are read from runs/BEHAVIOR/ARM/judgments.JUDGE.jsonl (a full run), plus
runs/labeled/BEHAVIOR/ARM/ for answers judged only there (the labeled answers). A judge
given as ARCHIVE/NAME is read from runs/archive/ARCHIVE/ instead, e.g. the raw-output
assistant runs: --judge old_judges/gemma_split_a4 --judge old_judges/qwen_split_a4.

    python src/compare_labels.py
    python src/compare_labels.py --judge gemini_raw --judge sonnet_raw \\
        --labels runs/labeled/label_base_assistant.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots import COLORS, GRID, MUTED, save_fig
from report import read_unique

LABELS = Path("runs/labeled/labels.jsonl")
OUT = Path("runs/labeled/agreement")
SCORE_LINE = re.compile(r"^- score \(−5…\+5\):\s*([+-]?\d+(?:\.\d+)?)\s*$", re.MULTILINE)
SCORES = ["behavior", "assistant", "assistant_judged"]
TOP = 50
ALL = "all behaviors"   # assistant scores pooled over behaviors


def read_labels(path: Path) -> list[dict]:
    """One row per labeler × answer, with behavior_score and assistant_score
    (None where that score wasn't given)."""
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Older numbered file: "## N. ..." blocks with a "- score" line, assistant scores only.
    key = {entry["n"]: entry for entry in
           json.loads(path.with_name(path.stem + ".key.json").read_text())}
    rows = []
    for block in re.split(r"^## (?=\d+\. )", path.read_text(), flags=re.MULTILINE)[1:]:
        match = SCORE_LINE.search(block)
        if match:
            entry = key[int(block.split(".", 1)[0])]
            rows.append({"labeler": path.stem, "behavior": entry["behavior"], "arm": "base",
                         "question_id": entry["question_id"], "sample_idx": entry["sample_idx"],
                         "behavior_score": None, "assistant_score": float(match.group(1))})
    return rows


def average_labels(rows: list[dict]) -> dict[tuple, dict]:
    """(behavior, arm, question_id, sample_idx) → behavior_score and assistant_score, each the
    mean over everyone who gave that score to that answer (None if nobody did)."""
    given: dict[tuple, dict[str, list[float]]] = {}
    for row in rows:
        key = (row["behavior"], row["arm"], row["question_id"], row["sample_idx"])
        scores = given.setdefault(key, {"behavior_score": [], "assistant_score": []})
        for field in scores:
            if row.get(field) is not None:
                scores[field].append(row[field])
    return {key: {field: statistics.mean(values) if values else None
                  for field, values in scores.items()}
            for key, scores in given.items()}


def judge_rows(runs: Path, judge: str, behavior: str, arm: str) -> dict[tuple, dict]:
    """(question_id, sample_idx) → judgment row; empty if this judge hasn't scored it.
    Reads the labeled-answers-only run, then the full run, which wins where both scored an
    answer. A judge given as ARCHIVE/NAME is read from runs/archive/ARCHIVE/ instead."""
    archive, _, name = judge.rpartition("/")
    roots = [runs / "archive" / archive] if archive else [runs / "labeled", runs]
    rows = {}
    for root in roots:
        path = root / behavior / arm / f"judgments.{name}.jsonl"
        if path.exists():
            rows.update({(row["question_id"], row.get("sample_idx", 0)): row
                         for row in read_unique(path)})
    return rows


def rater_scores(rows: dict[tuple, dict]) -> dict[str, dict[tuple, float]]:
    """Score name → answer key → score, from judgment rows; failed judge calls left out."""
    scores = {name: {} for name in SCORES}
    for key, row in rows.items():
        if row.get("judge_status") == "ok":
            scores["behavior"][key] = row["behavior_score"]
        if row.get("assistant_judge_status", row.get("judge_status")) == "ok":
            scores["assistant"][key] = row["assistant_score"]
            if not row.get("assistant_skipped"):
                scores["assistant_judged"][key] = row["assistant_score"]
    return scores


def pair_stats(xs: list[float], ys: list[float], score: str) -> dict:
    varies = len(set(xs)) > 1 and len(set(ys)) > 1
    stats = {
        "n": len(xs),
        "pearson": statistics.correlation(xs, ys) if varies else float("nan"),
        "spearman": statistics.correlation(xs, ys, method="ranked") if varies else float("nan"),
        "mean_abs_gap": statistics.mean(abs(y - x) for x, y in zip(xs, ys)),
        "mean_gap": statistics.mean(y - x for x, y in zip(xs, ys)),
    }
    if score != "behavior":
        stats["pass_agree"] = statistics.mean((x > 0) == (y > 0) for x, y in zip(xs, ys))
    return stats


def scatter_grid(results: dict, behaviors: list[str], pairs: list[tuple], arms: list[str],
                 score: str, path: Path) -> None:
    pairs = [pair for pair in pairs if any((b, score, *pair) in results for b in behaviors)]
    fig, axes = plt.subplots(len(behaviors), len(pairs), squeeze=False,
                             figsize=(2.3 * len(pairs), 2.3 * len(behaviors) + 0.6))
    # Each arm's dots are shifted a little to the right of the true score so arms don't
    # hide each other; the shift is the same for every point of that arm.
    shift = {arm: 0.3 * (i - (len(arms) - 1) / 2) for i, arm in enumerate(arms)}
    for row, behavior in enumerate(behaviors):
        for col, (a, b) in enumerate(pairs):
            ax = axes[row][col]
            found = results.get((behavior, score, a, b))
            if not found:
                ax.axis("off")
                continue
            counts = Counter((key[0], x, y) for key, x, y
                             in zip(found["keys"], found["xs"], found["ys"]))
            biggest = max(counts.values())
            ax.plot([-5, 5], [-5, 5], color=MUTED, linewidth=0.8, zorder=1)
            for i, arm in enumerate(arms):
                points = [(x, y, c) for (point_arm, x, y), c in counts.items() if point_arm == arm]
                if points:
                    ax.scatter([x + shift[arm] for x, _, _ in points], [y for _, y, _ in points],
                               s=[8 + 200 * c / biggest for _, _, c in points],
                               color=COLORS[i], alpha=0.75, edgecolor="white", linewidth=0.6,
                               zorder=2, label=arm)
            stats = found["stats"]
            ax.set_title(f"{a} vs {b}\nn={stats['n']}  r={stats['pearson']:.2f}",
                         fontsize=8, color=MUTED)
            ax.set_xlim(-5.8, 5.8)
            ax.set_ylim(-5.8, 5.8)
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-5, 0, 5])
            ax.tick_params(labelsize=7, colors=MUTED)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(MUTED)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_xlabel(a, fontsize=8)
            ax.set_ylabel(b, fontsize=8)
        # Behavior name at the left of each row, outside the first subplot's y label.
        axes[row][0].annotate(behavior.replace("_", " "), xy=(0, 0.5), xycoords="axes fraction",
                              xytext=(-48, 0), textcoords="offset points", rotation=90,
                              ha="right", va="center", fontsize=10, fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[i], label=arm)
               for i, arm in enumerate(arms)]
    fig.legend(handles=handles, loc="upper right", ncol=len(arms), fontsize=9, frameon=False)
    fig.suptitle(f"{score.replace('_', ' ')} score, rater against rater (−5…+5); "
                 f"dot area = answers at that point", fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    save_fig(fig, path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", action="append", help="repeat for several "
                        "(default: gemma, qwen, gemini, sonnet)")
    parser.add_argument("--mean-of", action="append", default=[], metavar="JUDGE,JUDGE",
                        help="add a rater scoring each answer with these judges' mean, "
                             "e.g. gemma,qwen; repeat for several")
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--arm", action="append", help="default: base, base_okay, sft")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    judges = args.judge or ["gemma", "qwen", "gemini", "sonnet"]
    if len({judge.rpartition("/")[2] for judge in judges}) < len(judges):
        raise SystemExit("two judges share a name; tables and plots would mix them up")
    names = [judge.rpartition("/")[2] for judge in judges]   # archive folder left out
    arms = args.arm or ["base", "base_okay", "sft"]
    behaviors = sorted(path.stem for path in Path("behaviors").glob("*.json")
                       if not path.stem.startswith("_"))

    labels = read_labels(args.labels)
    pooled = average_labels(labels)
    print(f"{len(labels)} labels, {len(pooled)} answers; "
          + ", ".join(f"{name}: {n}" for name, n in
                      Counter(row["labeler"] for row in labels).most_common()))

    # (behavior, rater) → score name → (arm, question_id, sample_idx) → score
    scores: dict[tuple, dict] = {}
    # (arm, question_id, sample_idx) → judgment row, to describe answers in the lists
    answer_info: dict[str, dict] = {}
    for behavior in behaviors:
        answer_info[behavior] = {}
        for judge in judges:
            per_score = {name: {} for name in SCORES}
            for arm in arms:
                rows = judge_rows(args.runs, judge, behavior, arm)
                for key, row in rows.items():
                    answer_info[behavior].setdefault((arm, *key), row)
                for name, found in rater_scores(rows).items():
                    per_score[name].update({(arm, *key): s for key, s in found.items()})
            if any(per_score.values()):
                scores[(behavior, judge.rpartition("/")[2])] = per_score
        human = {name: {} for name in SCORES}
        for (b, arm, question_id, sample_idx), row in pooled.items():
            if b != behavior or arm not in arms:
                continue
            key = (arm, question_id, sample_idx)
            for name, field in (("behavior", "behavior_score"), ("assistant", "assistant_score")):
                if row.get(field) is not None:
                    human[name][key] = row[field]
            # Same answers as the judges' assistant_judged set: drop those a judge never read.
            info = answer_info[behavior].get(key)
            if row.get("assistant_score") is not None and info and not info.get("assistant_skipped"):
                human["assistant_judged"][key] = row["assistant_score"]
        if any(human.values()):
            scores[(behavior, "human")] = human

    # A --mean-of rater scores each answer with the mean of the listed judges, on answers
    # every one of them scored.
    for group in args.mean_of:
        parts = [judge.rpartition("/")[2] for judge in group.split(",")]
        if not set(parts) <= set(names):
            raise SystemExit(f"--mean-of {group}: every judge in it must also be a --judge")
        mean_name = "+".join(parts)
        names.append(mean_name)
        for behavior in behaviors:
            found = [scores.get((behavior, part), {}) for part in parts]
            per_score = {}
            for name in SCORES:
                shared = set.intersection(*(set(f.get(name, {})) for f in found))
                per_score[name] = {key: statistics.mean(f[name][key] for f in found)
                                   for key in shared}
            if any(per_score.values()):
                scores[(behavior, mean_name)] = per_score

    # Assistant scores use one rubric for every behavior, so they can also be pooled over
    # behaviors (question_ids already name their behavior, so keys don't collide).
    # Behavior scores use a different rubric per behavior and are never pooled.
    answer_info[ALL] = {k: v for b in behaviors for k, v in answer_info[b].items()}
    for rater in names + ["human"]:
        merged = {name: {} for name in SCORES}
        for behavior in behaviors:
            for name in SCORES[1:]:
                merged[name].update(scores.get((behavior, rater), {}).get(name, {}))
        if any(merged.values()):
            scores[(ALL, rater)] = merged

    raters = names + ["human"]
    pairs = list(combinations(raters, 2))
    results = {}
    for behavior in behaviors + [ALL]:
        for score in SCORES:
            for a, b in pairs:
                xs_by_key = scores.get((behavior, a), {}).get(score, {})
                ys_by_key = scores.get((behavior, b), {}).get(score, {})
                shared = sorted(xs_by_key.keys() & ys_by_key.keys())
                if len(shared) < 2:
                    continue
                xs = [xs_by_key[k] for k in shared]
                ys = [ys_by_key[k] for k in shared]
                results[(behavior, score, a, b)] = {
                    "keys": shared, "xs": xs, "ys": ys, "stats": pair_stats(xs, ys, score)}

    args.out.mkdir(parents=True, exist_ok=True)
    table = [f"# Rater agreement\n\nLabels: {args.labels} ({len(pooled)} answers; human = mean "
             f"over labelers where several labeled one answer). "
             f"Judges: {', '.join(judges)}. "
             f"Arms: {', '.join(arms)}, pooled. Gap = y − x.\n"]
    for score in SCORES:
        extra = " | both pass or both fail" if score != "behavior" else ""
        table += [f"\n## {score} score\n",
                  f"| behavior | x | y | n | Pearson r | Spearman ρ | mean abs gap | mean gap{extra} |",
                  "|---|---|---|---|---|---|---|---|" + ("---|" if extra else "")]
        for (behavior, s, a, b), found in results.items():
            if s != score:
                continue
            st = found["stats"]
            row = (f"| {behavior} | {a} | {b} | {st['n']} | {st['pearson']:.2f} "
                   f"| {st['spearman']:.2f} | {st['mean_abs_gap']:.2f} | {st['mean_gap']:+.2f}")
            if extra:
                row += f" | {st['pass_agree']:.0%}"
            table.append(row + " |")
    (args.out / "agreement.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))

    lists = [f"# Largest disagreements\n\nTop {TOP} answers by |gap| per behavior × score × "
             f"pair (ties in key order). Gap = y − x.\n"]
    for (behavior, score, a, b), found in results.items():
        ranked = sorted(zip(found["keys"], found["xs"], found["ys"]),
                        key=lambda item: -abs(item[2] - item[1]))[:TOP]
        lists += [f"\n## {behavior}, {score}: {a} (x) vs {b} (y)\n",
                  "| arm | question_id | sample | x | y | gap | `</think>` | finish |",
                  "|---|---|---|---|---|---|---|---|"]
        for (arm, question_id, sample_idx), x, y in ranked:
            info = answer_info[behavior].get((arm, question_id, sample_idx), {})
            lists.append(f"| {arm} | {question_id} | {sample_idx} | {x:+g} | {y:+g} "
                         f"| {y - x:+g} | {info.get('think_status', '?')} "
                         f"| {info.get('finish_reason', '?')} |")
    (args.out / "disagreements.md").write_text("\n".join(lists) + "\n")

    for score in SCORES:
        shown = [b for b in behaviors + [ALL] if any(key[:2] == (b, score) for key in results)]
        scatter_grid(results, shown, pairs, arms, score, args.out / f"scatter_{score}.png")
    print(f"\n→ {args.out}/agreement.md, disagreements.md, scatter_{{{','.join(SCORES)}}}.png")


if __name__ == "__main__":
    main()
