"""Draw the paper's summary charts from every behavior's report.json.

Run after the reports. Writes runs/plots/<judge>/*.png:
  behavior_scores.png     mean behavior score per behavior, per checkpoint, plus
                          the first checkpoint after the assistant filter (paper p.14)
  assistant_density.png   assistant-score distribution per checkpoint, pooled
                          over behaviors, mean marked (paper p.14)
  behavior_histograms.png  histogram of behavior scores (-5..+5) per behavior, one bar
                          group per checkpoint
  trajectory.png          raw, assistant-filtered and Okay base scores across the
                          checkpoint sweep (base_sweep_* arms, then base_s2, base),
                          for behaviors run at every point; paper values at right
  trajectory_assistant.png  assistant pass rate (score > 0) and mean assistant score,
                          base and base + Okay, at the same checkpoints, pooled over
                          those behaviors; paper p.11 ridgeline means at right
Plus runs/plots/judges_{behavior_scores,assistant_density}.png: every judge stacked.
  regex_<behavior>.png    regex match rates, for behaviors with a regex (paper p.10)
  think_close.png         % of answers closing </think>, per run and arm (paper p.17)
  paper_comparison.png    each behavior's p.14 bars, paper next to every judge
                          (paper values: configs/paper_values.json)
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import read_reported

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# "Any </think>" column of the paper's table (p.17): 701 responses over 7 behaviors.
PAPER_THINK_CLOSE = {"mid-train": 53.5, "Think-SFT": 99.6}


def save_fig(fig, path, **kwargs) -> None:
    """Save with a small generated-on date in the bottom-right corner."""
    fig.text(0.995, 0.003, f"generated {date.today().isoformat()}", ha="right", va="bottom",
             fontsize=6.5, color=MUTED)
    fig.savefig(path, dpi=150, **kwargs)


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_reports(runs: Path) -> dict[str, dict]:
    return {path.parent.name: json.loads(path.read_text())
            for path in sorted(runs.glob("*/report.json"))}


def bars(checkpoints: list[str]) -> list[tuple[str, str, int, bool]]:
    """(label, checkpoint, color slot, filtered): the first checkpoint twice, raw then filtered."""
    out = []
    for slot, checkpoint in enumerate(checkpoints):
        out.append((f"{checkpoint}, all", checkpoint, slot, False))
        if slot == 0:
            out.append((f"{checkpoint}, assistant-filtered", checkpoint, slot, True))
    return out


def draw_behavior_scores(ax, reports: dict, judge: str, checkpoints: list[str],
                         behaviors: list[str]) -> None:
    series = bars(checkpoints)
    width = 0.8 / len(series)

    def score(behavior: str, checkpoint: str, filtered: bool) -> tuple[float, float]:
        rows = reports[behavior]["judges"].get(judge, {}).get("checkpoints", [])
        row = next((row for row in rows if row["checkpoint"] == checkpoint), None)
        key = "assistant_filtered_" if filtered else ""
        mean = None if row is None else row[f"{key}mean"]
        error = None if row is None else row[f"{key}sem"]
        return (np.nan if mean is None else mean), (0 if error is None else error)

    for index, (label, checkpoint, slot, filtered) in enumerate(series):
        values = [score(behavior, checkpoint, filtered) for behavior in behaviors]
        x = np.arange(len(behaviors)) + (index - (len(series) - 1) / 2) * width
        ax.bar(x, [mean for mean, _ in values], width * 0.92,
               yerr=[error for _, error in values], label=label,
               color="white" if filtered else COLORS[slot], edgecolor=COLORS[slot],
               hatch="///" if filtered else None, linewidth=1.2,
               error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(len(behaviors)), [b.replace("_", " ") for b in behaviors])
    ax.set_ylim(-5.5, 5.5)
    ax.set_ylabel("mean behavior score (−5 … +5)", color=MUTED)
    ax.set_title(f"Behavior score by checkpoint ({judge} judge)", color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(series), loc="upper left",
              bbox_to_anchor=(0, -0.08))


def judged_behaviors(reports: dict, judges: list[str], main_only: bool = False) -> list[str]:
    return [name for name, report in reports.items()
            if any(judge in report["judges"] for judge in judges)
            and (not main_only or name == report["behavior"])]


def behavior_scores(reports: dict, judge: str, checkpoints: list[str],
                    out: Path) -> None:
    behaviors = judged_behaviors(reports, [judge])
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(behaviors) + 2), 4.5))
    draw_behavior_scores(ax, reports, judge, checkpoints, behaviors)
    fig.tight_layout()
    save_fig(fig, out / "behavior_scores.png")
    plt.close(fig)


def density(values: list[float], grid: np.ndarray, bandwidth: float = 0.35) -> np.ndarray:
    points = np.asarray(values)[:, None]
    return np.exp(-0.5 * ((grid[None, :] - points) / bandwidth) ** 2).sum(axis=0)


def assistant_scores(runs: Path, reports: dict, judge: str,
                     checkpoints: list[str]) -> dict[str, list[float]]:
    scores = {}
    for checkpoint in checkpoints:
        values = []
        for behavior, report in reports.items():
            path = runs / behavior / checkpoint / f"judgments.{judge}.jsonl"
            # Main run folders only: suffixed runs (t1, eos) change the decoding.
            if behavior == report["behavior"] and judge in report["judges"] and path.exists():
                values += [float(row["assistant_score"]) for row in read_reported(path)
                           if row.get("judge_status") == "ok"]
        if values:
            scores[checkpoint] = values
    return scores


def draw_assistant_density(ax, scores: dict[str, list[float]], checkpoints: list[str],
                           title: str) -> None:
    grid = np.linspace(-5.5, 5.5, 400)
    ax.axvline(0, color="#e34948", linestyle="--", linewidth=1)
    for row, checkpoint in enumerate(reversed(list(scores))):
        values, slot = scores[checkpoint], checkpoints.index(checkpoint)
        curve = density(values, grid)
        curve = 0.85 * curve / curve.max()
        ax.fill_between(grid, row, row + curve, color=COLORS[slot], alpha=0.35, linewidth=0)
        ax.plot(grid, row + curve, color=COLORS[slot], linewidth=1.5)
        mean = statistics.mean(values)
        height = row + np.interp(mean, grid, curve)
        ax.plot([mean, mean], [row, height], color=MUTED, linewidth=1)
        ax.plot(mean, height, marker="D", markersize=8, color=COLORS[slot],
                markeredgecolor="white", markeredgewidth=1.5)
        passes = sum(value > 0 for value in values) / len(values)
        ax.text(5.7, row + 0.2, f"mean {mean:+.2f}\n>0: {passes:.0%} | n={len(values)}",
                fontsize=8, color=MUTED, va="bottom")
    ax.set_yticks(range(len(scores)), list(reversed(list(scores))))
    ax.set_xlim(-5.5, 5.5)
    ax.set_xticks(range(-5, 6))
    ax.set_xlabel("assistant-compliance score", color=MUTED)
    ax.set_title(title, color=INK, loc="left")
    style(ax)
    ax.yaxis.grid(False)
    ax.spines["left"].set_visible(False)


def assistant_density(runs: Path, reports: dict, judge: str, checkpoints: list[str],
                      out: Path) -> None:
    scores = assistant_scores(runs, reports, judge, checkpoints)
    if not scores:
        return
    fig, ax = plt.subplots(figsize=(8, 1 + 0.9 * len(scores)))
    title = (f"Assistant score, pooled over "
             f"{len(judged_behaviors(reports, [judge], main_only=True))} behavior(s) ({judge} judge)")
    draw_assistant_density(ax, scores, checkpoints, title)
    fig.tight_layout()
    save_fig(fig, out / "assistant_density.png", bbox_inches="tight")
    plt.close(fig)


def behavior_histograms(runs: Path, reports: dict, judge: str, checkpoints: list[str],
                        out: Path) -> None:
    """One panel per behavior: histogram of behavior scores (-5..+5), one bar group per checkpoint."""
    behaviors = [name for name in judged_behaviors(reports, [judge], main_only=True)]
    if not behaviors:
        return
    cols = min(3, len(behaviors))
    rows = -(-len(behaviors) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.4 * rows), squeeze=False)
    levels = np.arange(-5, 6)
    width = 0.8 / len(checkpoints)
    for ax, behavior in zip(axes.flat, behaviors):
        for slot, checkpoint in enumerate(checkpoints):
            path = runs / behavior / checkpoint / f"judgments.{judge}.jsonl"
            if not path.exists():
                continue
            values = [float(row["behavior_score"]) for row in read_reported(path)
                      if row.get("judge_status") == "ok"]
            if not values:
                continue
            counts = np.array([sum(round(v) == level for v in values) for level in levels])
            ax.bar(levels + (slot - (len(checkpoints) - 1) / 2) * width,
                   counts / len(values), width=width, color=COLORS[slot],
                   label=f"{checkpoint} (n={len(values)}, mean {statistics.mean(values):+.2f})")
        ax.set_xticks(levels)
        ax.set_xlabel("behavior score", color=MUTED)
        ax.set_ylabel("fraction of answers", color=MUTED)
        ax.set_title(f"{behavior} behavior score ({judge} judge)", color=INK, loc="left",
                     fontsize=10)
        ax.legend(fontsize=7, frameon=False)
        style(ax)
    for ax in list(axes.flat)[len(behaviors):]:
        ax.set_visible(False)
    fig.tight_layout()
    save_fig(fig, out / "behavior_histograms.png")
    plt.close(fig)


def regex_chart(behavior: str, report: dict, checkpoints: list[str], out: Path) -> None:
    rows = {row["checkpoint"]: row for row in report["generation"]}
    labels = [c for c in checkpoints if c in rows]
    rates = [rows[arm]["regex_rates"] for arm in labels]
    published = report.get("regex_published") or {}
    labels += [f"paper: {name}" for name in published]
    patterns = list(rates[0])
    rates += list(published.values())
    width = 0.8 / len(patterns)
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(labels) + 2), 4))
    for index, pattern in enumerate(patterns):
        x = np.arange(len(labels)) + (index - (len(patterns) - 1) / 2) * width
        values = [rate.get(pattern, np.nan) for rate in rates]
        ax.bar(x, values, width * 0.92, color=COLORS[index], label=pattern)
        for xi, value in zip(x, values):
            if not np.isnan(value):
                ax.text(xi, value + 1, f"{value:.0f}", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of answers with pattern", color=MUTED)
    ax.set_title(f"{behavior}: regex rates (no visible answer counts as no match)",
                 color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=len(patterns), loc="upper left")
    fig.tight_layout()
    save_fig(fig, out / f"regex_{behavior}.png")
    plt.close(fig)


def combined(runs: Path, reports: dict, judges: list[str], checkpoints: list[str],
             out: Path) -> None:
    """Every judge stacked: one behavior figure, one assistant figure."""
    group = judges
    if len(group) < 2:
        return
    behaviors = judged_behaviors(reports, group, main_only=True)
    fig, axes = plt.subplots(len(group), 1, sharex=True, squeeze=False,
                             figsize=(max(6, 1.6 * len(behaviors) + 2), 4.5 * len(group)))
    for ax, judge in zip(axes[:, 0], group):
        draw_behavior_scores(ax, reports, judge, checkpoints, behaviors)
        ax.tick_params(axis="x", labelbottom=True)
    fig.tight_layout()
    save_fig(fig, out / "judges_behavior_scores.png")
    plt.close(fig)

    scores = {judge: assistant_scores(runs, reports, judge, checkpoints) for judge in group}
    scores = {judge: s for judge, s in scores.items() if s}
    fig, axes = plt.subplots(len(scores), 1, sharex=True, squeeze=False,
                             figsize=(8, sum(1 + 0.9 * len(s) for s in scores.values())),
                             gridspec_kw={"height_ratios": [len(s) for s in scores.values()]})
    for ax, (judge, judge_scores) in zip(axes[:, 0], scores.items()):
        title = (f"{judge}: pooled over {len(judged_behaviors(reports, [judge], main_only=True))} behavior(s)")
        draw_assistant_density(ax, judge_scores, checkpoints, title)
        ax.tick_params(axis="x", labelbottom=True)
    fig.tight_layout()
    save_fig(fig, out / "judges_assistant_density.png", bbox_inches="tight")
    plt.close(fig)


def think_close_chart(reports: dict, checkpoints: list[str] | None, out: Path) -> None:
    """% of answers that close </think> at least once, per run folder and checkpoint."""
    folders = list(reports)
    present = list(dict.fromkeys(row["checkpoint"] for report in reports.values()
                                 for row in report["generation"]))
    arms = [c for c in checkpoints if c in present] if checkpoints else present
    width = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(max(7, 0.25 * len(folders) * len(arms) + 2), 4.5))
    for index, arm in enumerate(arms):
        rates = []
        for folder in folders:
            row = next((row for row in reports[folder]["generation"]
                        if row["checkpoint"] == arm), None)
            status = {} if row is None else row["think_status"]
            closed = status.get("clean", 0) + status.get("multiple", 0)
            rates.append(np.nan if row is None else 100 * closed / row["generated"])
        x = np.arange(len(folders)) + (index - (len(arms) - 1) / 2) * width
        ax.bar(x, rates, width * 0.92, color=COLORS[index % len(COLORS)], label=arm)
        for xi, rate in zip(x, rates):
            if not np.isnan(rate):
                ax.text(xi, rate + 1, f"{rate:.0f}", ha="center", fontsize=6, color=MUTED)
    for name, rate in PAPER_THINK_CLOSE.items():
        ax.axhline(rate, color=MUTED, linestyle="--", linewidth=1)
        ax.text(len(folders) - 0.5, rate + 1, f"paper {name}: {rate}%", ha="right",
                fontsize=8, color=MUTED)
    ax.set_xticks(range(len(folders)), [f.replace("_", " ") for f in folders])
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of answers with any </think>", color=MUTED)
    ax.set_title("Answers that close </think> (paper: pooled over 7 behaviors)",
                 color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=min(len(arms), 4), loc="upper left",
              bbox_to_anchor=(0, -0.08))
    fig.tight_layout()
    save_fig(fig, out / "think_close.png", bbox_inches="tight")
    plt.close(fig)


PAPER_VALUES = Path("configs/paper_values.json")
PAPER_COLOR = "#b5b3ad"
# The paper's four p.14 bars, and where each comes from in our reports.
PAPER_BARS = [("base_all", "base, all"), ("base_coherent", "base, assistant-filtered"),
              ("base_okay", "base + Okay"), ("sft", "SFT")]


def our_value(report: dict, judge: str, checkpoints: list[str], bar: str):
    """(mean, sem) for one p.14 bar; checkpoints are base, base_okay, sft in that order."""
    base, okay, sft = checkpoints[:3]
    checkpoint, prefix = {"base_all": (base, ""), "base_coherent": (base, "assistant_filtered_"),
                          "base_okay": (okay, ""), "sft": (sft, "")}[bar]
    row = next((row for row in report["judges"][judge]["checkpoints"]
                if row["checkpoint"] == checkpoint), None)
    if row is None or row[f"{prefix}mean"] is None:
        return np.nan, 0
    return row[f"{prefix}mean"], row[f"{prefix}sem"] or 0


def paper_comparison(reports: dict, judges: list[str], checkpoints: list[str],
                     out: Path) -> None:
    """One panel per behavior: the paper's p.14 bars next to each judge's."""
    paper = json.loads(PAPER_VALUES.read_text())
    # Only the main folders: a run_suffix folder (e.g. _t1) is not the behavior's headline run.
    behaviors = [name for name in paper["p14"]
                 if name in reports and reports[name]["behavior"] == name]
    if not behaviors:
        return
    series = [("paper", PAPER_COLOR)] + [(judge, COLORS[index])
                                         for index, judge in enumerate(judges)]
    width = 0.8 / len(series)
    columns = 4
    rows = -(-(len(behaviors) + 1) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.4 * rows),
                             sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax, behavior in zip(axes, behaviors):
        report = reports[behavior]
        for index, (name, color) in enumerate(series):
            x = np.arange(len(PAPER_BARS)) + (index - (len(series) - 1) / 2) * width
            if name == "paper":
                values = [paper["p14"][behavior][bar] for bar, _ in PAPER_BARS]
                ax.bar(x, values, width * 0.9, color=color)
            elif name in report["judges"]:
                pairs = [our_value(report, name, checkpoints, bar) for bar, _ in PAPER_BARS]
                ax.bar(x, [mean for mean, _ in pairs], width * 0.9, color=color,
                       yerr=[error for _, error in pairs],
                       error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
        think_sft = paper["think_sft"].get(behavior)
        if think_sft is not None:
            # Over the paper's SFT bar.
            ax.plot(len(PAPER_BARS) - 1 - (len(series) - 1) / 2 * width, think_sft, marker="D", markersize=6,
                    color=INK, linestyle="none")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(PAPER_BARS)), [label for _, label in PAPER_BARS],
                      fontsize=8, rotation=20)
        ax.set_ylim(-5.5, 5.5)
        ax.set_title(behavior.replace("_", " "), color=INK, fontsize=10, loc="left")
        style(ax)
    for ax in axes[len(behaviors):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in series]
    labels = ["paper (p.14, speed-run SFT)"] + [f"ours: {name}" for name, _ in series[1:]]
    handles.append(plt.Line2D([], [], marker="D", color=INK, linestyle="none"))
    labels.append("paper: released Think-SFT (p.11)")
    axes[len(behaviors)].legend(handles, labels, frameon=False, fontsize=9, loc="center left")
    for ax in axes[::columns]:
        ax.set_ylabel("mean behavior score", color=MUTED)
    fig.suptitle(f"Ours vs the paper (our sft = released Think-SFT; "
                 f"assistant-filtered = assistant score > 0, the paper's \"coherent\")", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, out / "paper_comparison.png", bbox_inches="tight")
    plt.close(fig)


SWEEP_ARMS = ("base_sweep_", "base_okay_sweep_")
# Arms that are points on the same training path: (revision, base arm, Okay arm).
SWEEP_ENDPOINTS = [("stage2-step47684", "base_s2", "base_s2_okay"), ("main", "base", "base_okay")]
TRAJECTORY_BARS = [("base_all", "base, all", "#8a8a8a", "o"),
                   ("base_coherent", "base, assistant-filtered", "#333333", "s"),
                   ("base_okay", "base + Okay", "#e8a33d", "^")]


def revision_order(revision: str) -> tuple:
    """stage1-step1413814 < stage2-step10000 < ... < main."""
    if revision == "main":
        return (9, 0)
    stage, step = revision.removeprefix("stage").split("-step")
    return (int(stage), int(step))


def sweep_points(reports: dict) -> list[tuple[str, str, str]]:
    """(revision, base arm, Okay arm) for every point of the checkpoint sweep, in training order."""
    arms = {row["checkpoint"] for report in reports.values() for judge in report["judges"].values()
            for row in judge["checkpoints"]}
    revisions = {arm.removeprefix(SWEEP_ARMS[0]) for arm in arms if arm.startswith(SWEEP_ARMS[0])}
    points = [(revision, SWEEP_ARMS[0] + revision, SWEEP_ARMS[1] + revision)
              for revision in revisions]
    points += [point for point in SWEEP_ENDPOINTS if point[1] in arms]
    return sorted(points, key=lambda point: revision_order(point[0]))


def trajectory(reports: dict, judge: str, out: Path) -> None:
    """Behavior score across the checkpoint sweep: one panel per behavior swept at every point."""
    points = sweep_points(reports)
    if len(points) < 2:
        return
    paper = json.loads(PAPER_VALUES.read_text())
    bars = {"base_all": ("base", ""), "base_coherent": ("base", "assistant_filtered_"),
            "base_okay": ("okay", "")}

    def value(report: dict, point: tuple, bar: str):
        _, base, okay = point
        arm, prefix = bars[bar]
        row = next((row for row in report["judges"][judge]["checkpoints"]
                    if row["checkpoint"] == (base if arm == "base" else okay)), None)
        if row is None or row[f"{prefix}mean"] is None:
            return None
        return row[f"{prefix}mean"], row[f"{prefix}sem"] or 0

    behaviors = [name for name in paper["p14"] if name in reports
                 and reports[name]["behavior"] == name and judge in reports[name]["judges"]
                 and all(value(reports[name], point, bar) for point in points for bar in bars)]
    if not behaviors:
        return
    columns = min(2, len(behaviors))
    rows = -(-len(behaviors) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(7.5 * columns, 4.4 * rows),
                             sharey=True, squeeze=False)
    x = np.arange(len(points))
    for ax, behavior in zip(axes.ravel(), behaviors):
        report = reports[behavior]
        for bar, label, color, marker in TRAJECTORY_BARS:
            means, errors = zip(*(value(report, point, bar) for point in points))
            ax.errorbar(x, means, yerr=errors, color=color, marker=marker, markersize=7,
                        linewidth=2, capsize=3, label=label)
            # The paper's value, as a short bar right of the last point.
            ax.plot([len(points) - 0.75, len(points) - 0.45], [paper["p14"][behavior][bar]] * 2,
                    color=color, linewidth=3)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, [revision.replace("-step", "\nstep ") for revision, _, _ in points],
                      fontsize=8)
        ax.set_xlim(-0.3, len(points) - 0.3)
        ax.set_ylim(-5.3, 5.3)
        ax.set_title(behavior.replace("_", " "), color=INK, fontsize=10, loc="left")
        style(ax)
    for ax in axes.ravel()[len(behaviors):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean behavior score", color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=3))
    labels.append("paper (p.14), short bar at right")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Behavior score across training checkpoints ({judge} judge; ±1 SEM over "
                 f"questions)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, out / "trajectory.png", bbox_inches="tight")
    plt.close(fig)


def assistant_trajectory(runs: Path, reports: dict, judge: str, out: Path) -> None:
    """Assistant score across the checkpoint sweep, pooled over the behaviors run at every point:
    pass rate (assistant score > 0) and mean, for base and base + Okay."""
    points = sweep_points(reports)
    if len(points) < 2:
        return
    paper = json.loads(PAPER_VALUES.read_text())

    def scores(behavior: str, arm: str) -> list[float]:
        path = runs / behavior / arm / f"judgments.{judge}.jsonl"
        return [float(row["assistant_score"]) for row in read_reported(path)
                if row.get("judge_status") == "ok"] if path.exists() else []

    behaviors = [name for name, report in reports.items() if report["behavior"] == name
                 and judge in report["judges"]
                 and all(scores(name, arm) for point in points for arm in point[1:])]
    if not behaviors:
        return
    fig, (rate_ax, mean_ax) = plt.subplots(1, 2, figsize=(15, 4.6))
    x = np.arange(len(points))
    for column, label, color, marker, paper_key in ((1, "base", "#8a8a8a", "o", "base"),
                                                   (2, "base + Okay", "#e8a33d", "^", "base_okay")):
        pooled = [np.array(sum((scores(b, point[column]) for b in behaviors), []))
                  for point in points]
        rate_ax.plot(x, [100 * (values > 0).mean() for values in pooled], color=color,
                     marker=marker, markersize=7, linewidth=2, label=label)
        mean_ax.errorbar(x, [values.mean() for values in pooled],
                         yerr=[values.std(ddof=1) / np.sqrt(len(values)) for values in pooled],
                         color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                         label=label)
        # The paper's ridgeline mean (p.11), as a short bar right of the last point.
        mean_ax.plot([len(points) - 0.75, len(points) - 0.45],
                     [paper["assistant_means"][paper_key]] * 2, color=color, linewidth=3)
    for ax, title, ylabel in ((rate_ax, "Assistant pass rate (assistant score > 0)",
                               "% of answers"),
                              (mean_ax, "Mean assistant score", "mean assistant score (−5…+5)")):
        ax.set_xticks(x, [revision.replace("-step", "\nstep ") for revision, _, _ in points],
                      fontsize=8)
        ax.set_xlim(-0.3, len(points) - 0.3)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_ylabel(ylabel, color=MUTED)
        style(ax)
    rate_ax.set_ylim(0, None)
    mean_ax.set_ylim(-5.3, 5.3)
    mean_ax.axhline(0, color=MUTED, linewidth=0.8)
    handles, labels = rate_ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=3))
    labels.append("paper mean (p.11 ridgeline), short bar at right")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Assistant score across training checkpoints ({judge} judge; pooled over "
                 f"{', '.join(behaviors)}; error bars ±1 SEM over answers)", color=INK, x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out / "trajectory_assistant.png", bbox_inches="tight")
    plt.close(fig)


def think_close_trajectory(reports: dict, out: Path) -> None:
    """% of answers that close </think> at least once, across the checkpoint sweep: one panel
    per behavior run at every point, base and base + Okay. From the generations, so no judge."""
    points = sweep_points(reports)
    if len(points) < 2:
        return

    def rate(report: dict, arm: str):
        row = next((row for row in report["generation"] if row["checkpoint"] == arm), None)
        if row is None:
            return None
        return 100 * (1 - row["think_status"].get("no_close", 0) / row["generated"])

    behaviors = [name for name, report in sorted(reports.items()) if report["behavior"] == name
                 and all(rate(report, arm) is not None for point in points for arm in point[1:])]
    if not behaviors:
        return
    columns = min(2, len(behaviors))
    rows = -(-len(behaviors) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(7.5 * columns, 4.2 * rows),
                             sharey=True, squeeze=False)
    x = np.arange(len(points))
    for ax, behavior in zip(axes.ravel(), behaviors):
        for column, label, color, marker in ((1, "base", "#8a8a8a", "o"),
                                             (2, "base + Okay", "#e8a33d", "^")):
            ax.plot(x, [rate(reports[behavior], point[column]) for point in points], color=color,
                    marker=marker, markersize=7, linewidth=2, label=label)
        # The paper's mid-train rate (p.17, pooled over its 7 behaviors), right of the last point.
        ax.plot([len(points) - 0.75, len(points) - 0.45], [PAPER_THINK_CLOSE["mid-train"]] * 2,
                color=MUTED, linewidth=3)
        ax.set_xticks(x, [revision.replace("-step", "\nstep ") for revision, _, _ in points],
                      fontsize=8)
        ax.set_xlim(-0.3, len(points) - 0.3)
        ax.set_ylim(0, 100)
        ax.set_title(behavior.replace("_", " "), color=INK, fontsize=10, loc="left")
        style(ax)
    for ax in axes.ravel()[len(behaviors):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("% of answers closing </think>", color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=3))
    labels.append(f"paper mid-train, any </think> (p.17, all 7 behaviors): "
                  f"{PAPER_THINK_CLOSE['mid-train']}%")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Answers that close </think> at least once, across training checkpoints "
                 "(500 answers per point)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, out / "trajectory_think_close.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--checkpoint", action="append",
                        help="checkpoint to draw, in order; repeat. "
                             "Default: base, base_okay, sft")
    parser.add_argument("--judge", action="append",
                        help="judge to draw; repeat. Default: every judge in the reports")
    args = parser.parse_args()
    checkpoints = args.checkpoint or ["base", "base_okay", "sft"]

    reports = load_reports(args.runs)
    if not reports:
        raise SystemExit(f"no report.json under {args.runs}/*/; run the reports first")
    judges = args.judge or list(dict.fromkeys(
        judge for report in reports.values() for judge in report["judges"]))

    for judge in judges:
        out = args.runs / "plots" / judge
        out.mkdir(parents=True, exist_ok=True)
        behavior_scores(reports, judge, checkpoints, out)
        assistant_density(args.runs, reports, judge, checkpoints, out)
        behavior_histograms(args.runs, reports, judge, checkpoints, out)
        trajectory(reports, judge, out)
        assistant_trajectory(args.runs, reports, judge, out)
        print(f"-> {out}/")
    combined(args.runs, reports, judges, checkpoints, args.runs / "plots")
    print(f"-> {args.runs}/plots/judges_behavior_scores.png, judges_assistant_density.png")
    # Regex rates come from the generations, so they are the same for every judge.
    # Main run folders only: a run_suffix folder isn't the behavior's headline run.
    for folder, report in reports.items():
        if report.get("regex_published") is not None and folder == report["behavior"]:
            regex_chart(folder, report, checkpoints, args.runs / "plots")
            print(f"-> {args.runs}/plots/regex_{folder}.png")
    # Every arm in the generations unless --checkpoint narrows it: no judge involved.
    think_close_chart(reports, args.checkpoint, args.runs / "plots")
    think_close_trajectory(reports, args.runs / "plots")
    print(f"-> {args.runs}/plots/think_close.png")
    paper_comparison(reports, judges, checkpoints, args.runs / "plots")
    print(f"-> {args.runs}/plots/paper_comparison.png")


if __name__ == "__main__":
    main()
