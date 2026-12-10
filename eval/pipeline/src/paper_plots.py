"""Copies of the paper's figures, filled with our numbers, one folder per judge.

Exploratory charts live in plots.py. Writes runs/paper_plots/<judge>/ (also gemma+qwen,
pooled, for the bar charts):
  base_vs_thinkSFT.png      base and Think-SFT, ours next to Lee et al.'s
  assistant_ridge.png       assistant-score densities per arm, pooled over behaviors
  per_behavior.png          raw base -> coherent base -> Okay prefill -> speed-run SFT
                            (paper) -> released Think-SFT

Error bars: ±1 SEM over questions (each question is
the mean of its samples). Bars taken from the paper have no error bars.
Plus runs/paper_plots/judges_<figure>.png: every judge stacked vertically.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots import PAPER_VALUES, density, load_reports, save_fig
from report import question_means, read_reported, sem

INK, MUTED = "#222222", "#666666"
GREEN, BLUE = "#1e8b4c", "#3b82f6"
# The paper's own bars, next to ours, in lighter shades of the same colors.
LIGHT_GREEN, LIGHT_BLUE = "#9fd3b4", "#a9c8fb"
LIGHT_GREY, DARK_GREY, OKAY_ORANGE, STEEL_BLUE = "#c4c4c4", "#6b6b6b", "#e8a33d", "#4a78a9"
# Colors sampled from Lee et al.'s ridgeline. Pre-mid = stage 1 end.
RIDGE_ROWS = [("base_sweep_stage1-step1413814", "Pre-mid base", "#6d727c"),
              ("base_okay_sweep_stage1-step1413814", "Pre-mid + Okay", "#8a8e97"),
              ("base", "Base", "#448a57"), ("base_okay", "Base + Okay", "#5ab3a3"),
              ("sft", "Think-SFT", "#4d7cee")]

BAR_LABELS = {"bold_formatting": "Bold\nformatting", "both_sides": "Both-sides",
                   "ethical_frameworks": "Ethical\nframeworks", "liberal_lean": "Liberal\nlean",
                   "china_friendly": "China-\nfriendly", "refuse_redirect": "Refusal",
                   "validate_feelings": "Validate\nfeelings"}
SHORT_LABELS = {"refuse_redirect": "refuse+redirect"}
POOLED = ["gemma", "qwen"]


def judge_for(report: dict, judge: str) -> str | None:
    judged = report["judges"].get(judge)
    if judged and judged["provenance"]["behavior"]["score_range"] == [-5, 5]:
        return judge
    return None


class Judges:
    """One plotted judge: a single judge, or several pooled ("gemma+qwen").

    Pooled: each question averages every judge's samples together, and each sample
    passes the coherent filter on its own judge's assistant score.
    """

    def __init__(self, names: list[str], reports: dict, runs: Path):
        self.names, self.reports, self.runs = names, reports, runs
        self.label = "+".join(names)
        self.used = {b: [judge_for(report, name) for name in names]
                     for b, report in reports.items()}
        self.behaviors = [b for b in reports if all(self.used[b])]

    def rows(self, behavior: str, checkpoint: str) -> list[dict]:
        out = []
        for name in self.used[behavior]:
            path = self.runs / behavior / checkpoint / f"judgments.{name}.jsonl"
            if path.exists():
                # Judgment files hold failed attempts too, only judge_status=ok is scored.
                out += [row for row in read_reported(path) if row.get("judge_status") == "ok"]
        return out

    def score(self, behavior: str, checkpoint: str, filtered: bool = False) -> tuple[float, float]:
        """(mean, sem) over questions, NaN if the arm is missing."""
        if len(self.names) == 1:
            rows = self.reports[behavior]["judges"][self.used[behavior][0]]["checkpoints"]
            row = next((row for row in rows if row["checkpoint"] == checkpoint), None)
            prefix = "assistant_filtered_" if filtered else ""
            if row is None or row[f"{prefix}mean"] is None:
                return np.nan, 0
            return row[f"{prefix}mean"], row[f"{prefix}sem"] or 0
        rows = self.rows(behavior, checkpoint)
        if not rows:
            return np.nan, 0
        values = list(question_means(rows)[1 if filtered else 0].values())
        return (statistics.mean(values), sem(values) or 0) if values else (np.nan, 0)

    def note(self) -> str:
        behavior = self.behaviors[0]
        protocol = self.reports[behavior]["judges"][self.used[behavior][0]]["provenance"][
            "judge_protocol"]
        if protocol.get("split"):
            return f"split judging, assistant on {protocol.get('assistant_input', 'raw')}"
        return "combined judge"


def draw_bars(ax, series: list[dict], behaviors: list[str], width: float, marks: bool) -> None:
    """series: dicts with label, color, values, errors (None for paper bars), paper (marks or None)."""
    for index, bar in enumerate(series):
        x = np.arange(len(behaviors)) + (index - (len(series) - 1) / 2) * width
        ax.bar(x, bar["values"], width * 0.92, color=bar["color"], label=bar["label"],
               linewidth=0, yerr=bar["errors"],
               error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for xi, mark in zip(x, (bar.get("paper") if marks else None) or []):
            if mark is not None:
                ax.plot([xi - width * 0.4, xi + width * 0.4], [mark, mark], color=INK, linewidth=1.6)


def arm(judges: Judges, checkpoint: str, filtered: bool = False) -> tuple[list, list]:
    pairs = [judges.score(b, checkpoint, filtered) for b in judges.behaviors]
    return [m for m, _ in pairs], [e for _, e in pairs]


def panel_title(ax, judges: Judges) -> None:
    ax.set_title(f"{judges.label} judge  ({judges.note()})", loc="left", fontsize=10, color=INK)


def draw_base_vs_think_sft(ax, judges: Judges, paper: dict, marks: bool) -> None:
    behaviors = judges.behaviors
    base, sft = arm(judges, "base"), arm(judges, "sft")
    # The paper's bars sit next to ours, so no marks on this one.
    series = [
        {"label": "Base (mid-trained), Lee et al.", "color": LIGHT_GREEN, "errors": None,
         "values": [paper["p14"][b]["base_all"] for b in behaviors]},
        {"label": "Base (mid-trained)", "color": GREEN, "values": base[0], "errors": base[1]},
        {"label": "Think-SFT (released), Lee et al.", "color": LIGHT_BLUE, "errors": None,
         "values": [paper["think_sft"][b] for b in behaviors]},
        {"label": "Think-SFT (released)", "color": BLUE, "values": sft[0], "errors": sft[1]},
    ]
    draw_bars(ax, series, behaviors, 0.8 / len(series), marks=False)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xticks(range(len(behaviors)), [BAR_LABELS[b] for b in behaviors], fontsize=10)
    ax.set_ylim(-5.2, 5.2)
    ax.tick_params(axis="y", labelleft=True)
    ax.set_ylabel("Slop-aware judge score  (−5 … +5)", color=INK)
    for spine in ax.spines.values():
        spine.set_color("#dddddd")
    ax.tick_params(length=0)
    panel_title(ax, judges)


def draw_per_behavior(ax, judges: Judges, paper: dict, marks: bool) -> None:
    behaviors = judges.behaviors

    def blog(key: str) -> list[float]:
        return [paper["p14"][b][key] for b in behaviors]

    series = [{"label": label, "color": color, "values": values, "errors": errors,
               "paper": blog(key)}
              for label, color, (values, errors), key in [
                  ("base, all", LIGHT_GREY, arm(judges, "base"), "base_all"),
                  ("base, coherent", DARK_GREY, arm(judges, "base", filtered=True), "base_coherent"),
                  ("base + Okay, all", OKAY_ORANGE, arm(judges, "base_okay"), "base_okay")]]
    series.append({"label": "speed-run, all (Lee et al.)", "color": STEEL_BLUE, "errors": None,
                   "values": blog("sft")})
    values, errors = arm(judges, "sft")
    series.append({"label": "Think-SFT (released), all", "color": BLUE, "values": values,
                   "errors": errors, "paper": [paper["think_sft"][b] for b in behaviors]})
    draw_bars(ax, series, behaviors, 0.85 / len(series), marks)
    ax.axhline(0, color="black", linewidth=1)
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelleft=True)
    ax.set_xticks(range(len(behaviors)),
                  [SHORT_LABELS.get(b, b.replace("_", " ")) for b in behaviors], rotation=20)
    ax.set_ylabel("mean behavior score")
    panel_title(ax, judges)


def draw_ridge(ax, judges: Judges, paper: dict, marks: bool) -> bool:
    rows = []
    for checkpoint, label, color in RIDGE_ROWS:
        values = [float(row["assistant_score"]) for b in judges.behaviors
                  for row in judges.rows(b, checkpoint)]
        if values:
            rows.append((checkpoint, label, color, values))
    if not rows:
        return False
    grid = np.linspace(-5.6, 5.6, 400)
    ax.axvline(0, color="#e34948", linestyle="--", linewidth=1)
    for row, (checkpoint, label, color, values) in enumerate(reversed(rows)):
        curve = density(values, grid)
        curve = 1.3 * curve / curve.max()
        ax.fill_between(grid, row, row + curve, color=color, alpha=0.45, linewidth=0)
        ax.plot(grid, row + curve, color=color, linewidth=1.2)
        mean, median = np.mean(values), np.median(values)
        height = row + np.interp(mean, grid, curve)
        ax.plot([mean, mean], [row, height], color=MUTED, linewidth=0.8)
        ax.plot(mean, height, marker="D", markersize=7, color=color, markeredgecolor=INK,
                markeredgewidth=0.8)
        paper_mean = paper["assistant_means"].get(checkpoint) if marks else None
        paper_text = "" if paper_mean is None else f"\nLee et al. mean {paper_mean:+.2f}"
        ax.text(5.8, row + 0.15, f"mean {mean:+.2f}\nmedian {median:+.0f} | n={len(values)}"
                f"{paper_text}", fontsize=8, color=MUTED, va="bottom")
        ax.text(-5.8, row + 0.15, label, fontsize=9, color=INK, ha="right", va="bottom")
    ax.set_yticks([])
    ax.set_xlim(-5.6, 5.6)
    ax.set_ylim(0, len(rows) + 0.4)
    ax.set_xticks(range(-5, 6))
    ax.set_xlabel("Assistant-compliance score")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{judges.label} judge, pooled over {len(judges.behaviors)} behaviors "
                 f"({judges.note()})", loc="left", fontsize=10, color=INK, pad=12)
    return True


FOOTNOTE = ("Error bars = ±1 SEM over questions (100 questions, each the mean of its samples); "
            "Lee et al. bars have none.")
MARKS_NOTE = " Short black line = Lee et al.'s value for that bar."
# name: (draw function, title, legend placement, panel width, panel height)
FIGURES = {
    "base_vs_thinkSFT": (draw_base_vs_think_sft, "Base vs Think-SFT, next to Lee et al.", "right", 13, 4.6),
    "per_behavior": (draw_per_behavior, "Per-behavior: raw base -> coherent base -> Okay "
                     "prefill -> speed-run SFT -> Think-SFT", "top", 14, 4.6),
    "assistant_ridge": (draw_ridge, "Assistant-compliance score densities by model", None, 10, 3.6),
}


def figure(name: str, panels: list[Judges], paper: dict, path: Path, marks: bool) -> None:
    draw, title, legend, width, height = FIGURES[name]
    fig, axes = plt.subplots(len(panels), 1, squeeze=False, sharey=legend is not None,
                             figsize=(width, height * len(panels) + 0.8))
    drawn = [draw(ax, judges, paper, marks) is not False for ax, judges in zip(axes[:, 0], panels)]
    if not any(drawn):
        plt.close(fig)
        return
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    if legend:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if marks and name != "base_vs_thinkSFT":
            handles.append(plt.Line2D([], [], color=INK, linewidth=1.6))
            labels.append("Lee et al. value")
        if legend == "right":
            fig.legend(handles, labels, title="Model", loc="center left",
                       bbox_to_anchor=(1.0, 0.5), fontsize=9, title_fontsize=10)
        else:
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.45 / fig.get_figheight()),
                       ncol=len(labels), frameon=False, fontsize=9)
        fig.text(0.01, 0.005, FOOTNOTE + (MARKS_NOTE if marks and name != "base_vs_thinkSFT" else "") + (" Coherent = assistant score > 0."
                                          if name == "per_behavior" else
                                          " Lee et al.'s Think-SFT bars are published table means, except Refusal."),
                 fontsize=7.5, color=MUTED, style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 1 - (0.8 if legend == "top" else 0.4) / fig.get_figheight()))
    save_fig(fig, path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--judge", action="append",
                        help="judge to draw; repeat. Default: every judge in the reports")
    parser.add_argument("--add-blog", dest="marks", action="store_true",
                        help="draw Lee et al.'s values over our bars (short black lines)")
    args = parser.parse_args()

    paper = json.loads(PAPER_VALUES.read_text())
    reports = load_reports(args.runs)
    reports = {name: report for name, report in reports.items() if report["behavior"] == name}
    behaviors = [name for name in paper["p14"] if name in reports]
    if not behaviors:
        raise SystemExit(f"no report.json under {args.runs}/*/ for the paper's behaviors")
    reports = {b: reports[b] for b in behaviors}
    judges = args.judge or [judge for judge in dict.fromkeys(
        judge for report in reports.values() for judge in report["judges"])]

    panels = [Judges([judge], reports, args.runs) for judge in judges]
    # Pooled behavior panel
    pooled = [judge for judge in POOLED if judge in judges]
    pooled = [Judges(pooled, reports, args.runs)] if len(pooled) > 1 else []
    panels = [judges for judges in panels if judges.behaviors]
    out = args.runs / "paper_plots"
    for judges in panels + pooled:
        (out / judges.label).mkdir(parents=True, exist_ok=True)
        for name in FIGURES:
            if name != "assistant_ridge" or judges not in pooled:
                figure(name, [judges], paper, out / judges.label / f"{name}.png", args.marks)
        print(f"-> {out / judges.label}/")
    for name in FIGURES:
        stacked = panels + (pooled if name != "assistant_ridge" else [])
        figure(name, stacked, paper, out / f"judges_{name}.png", args.marks)
        print(f"-> {out}/judges_{name}.png")


if __name__ == "__main__":
    main()
