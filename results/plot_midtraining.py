"""Plot the behavior score against the training step for every filter. Run: plot2.py scores.json JUDGE MODE out.png
MODE target: one panel per filter, with its target behavior. MODE grid: filters (rows) x behaviors (columns)."""
import json, os, re, sys
METRIC = os.environ.get("METRIC", "all")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows, judge, mode, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4]
JUDGES = {"qwen": "Qwen3-32B-AWQ, local", "qwen_or": "Qwen3-32B, OpenRouter", "gemma_or": "Gemma-3-27B, OpenRouter"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"top": ("#257de0", "o", "Top 10% removed"), "bottom": ("#f47230", "s", "Bottom 10% removed"),
          "random": ("#8e5bd0", "v", "Random 10% removed"), "control": ("#00b894", "D", "Control (no filter)"),
          "control_lr": ("#b8860b", "P", "Control, official learning rate slope"),
          "start": ("#666666", "^", "Before midtraining")}
BEHAVIORS = ["both_sides", "bold_formatting", "refuse_redirect"]
runs = {}  # (run, behavior) -> [(step, mean, sem)]
for r in rows:
    if r["judge"] != judge or r["rows"] < 500: continue
    a = r["arm"]
    if a == "base_okay_sweep_stage1-step1413814": run, step = "start", 0
    elif not a.endswith("_okay") or a == "base_okay": continue
    else:
        a = a[:-5]
        m = re.fullmatch(r"(.*)_s(\d+)", a)
        if m: run, step = m.group(1), int(m.group(2))
        elif a.endswith("_10b"): run, step = a[:-4], 4769
        elif a.endswith("_5b"): run, step = a[:-3], 2400
        else: run, step = a, 2400
    runs.setdefault((run, r["behavior"]), []).append((step, r["mean"], r["sem"]))

REFS = {(r["behavior"], r["arm"]): r["mean"] for r in rows if r["judge"] == judge and r["rows"] >= 500 and r["arm"] in ("base_okay", "sft")}

def draw(ax, filt, behavior, labels):
    if mode == "target_ref":
        for ref, label in (("base_okay", "released midtraining (full run)"), ("sft", "released SFT")):
            if (behavior, ref) in REFS:
                y = REFS[(behavior, ref)]
                ax.axhline(y, color="#8a8a8a", lw=1.2, ls=(0, (5, 3)), zorder=2)
                ax.text(4950, y + 0.12, f"{label} {y:.0f}%" if METRIC == "pass" else f"{label} {y:+.2f}", color=MUTED, fontsize=9.5, ha="right", va="bottom")
    names = {"top": f"{filt}_top10", "bottom": f"{filt}_bottom10", "random": "random10", "control": "control", "control_lr": "control_lr100b", "start": "start"}
    for key, (color, marker, label) in SERIES.items():
        pts = sorted(runs.get((names[key], behavior), []))
        if not pts: continue
        x, y, e = zip(*pts)
        dx = {"top": -30, "bottom": 30, "random": 60, "control": 0, "control_lr": -60, "start": 0}[key]
        x = [v + dx for v in x]
        main = key in ("top", "bottom")
        ax.errorbar(x, y, yerr=e, color=color, lw=2.2 if main else 1.6, marker=marker, ms=7 if main else (10 if key == "control_lr" else 6), mec="white",
                    mew=1.2, capsize=2.5, elinewidth=1.2, label=label, zorder=4 if main else 3, alpha=1 if main else 0.9)
        if labels and main:
            for xi, yi in zip(x, y):
                ax.annotate(f"{yi:.0f}" if METRIC == "pass" else f"{yi:+.1f}", (xi, yi), textcoords="offset points", xytext=(0, 9 if key == "bottom" else -15),
                            ha="center", fontsize=8.5, color=TEXT)
    ax.axhline(0, color="#bdbdbd", lw=1, zorder=1)
    ax.set_xlim(-200, 5000); ax.set_xticks([0, 800, 1600, 2400, 3200, 4000, 4769]); ax.set_ylim(*((0, 100) if METRIC == "pass" else (-4.8, 5.5 if mode == "target_ref" else None)))
    ax.axvline(2400, color="#d0d0d0", lw=1, ls=(0, (2, 3)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd"); ax.tick_params(length=0)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
if mode in ("target", "target_ref"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    for ax, b in zip(axes, BEHAVIORS):
        draw(ax, b, b, True)
        ax.set_title(f"Filter for {b}: questions of {b}" if METRIC == "pass" else f"Filter for {b}: score of {b}", fontsize=12, loc="left", pad=10)
        ax.set_xlabel("Training step (2,400 = 5B tokens, 4,769 = 10B)")
    axes[0].set_ylabel({"all": "Behavior score (−5 to +5)", "filtered": "Behavior score, assistant answers only", "pass": "Answers that pass the assistant filter (%)"}[METRIC])
    title, top = {"all": "Each filter, measured on its own target behavior", "filtered": "Each filter on its target behavior: only answers that pass the assistant filter", "pass": "Share of answers that pass the assistant filter (questions of the target behavior)"}[METRIC], 0.84
    flat = list(axes)
else:
    fig, axes = plt.subplots(3, 3, figsize=(16, 12.5), sharey=True, sharex=True)
    for i, f in enumerate(BEHAVIORS):
        for j, b in enumerate(BEHAVIORS):
            ax = axes[i][j]; draw(ax, f, b, False)
            if i == j:
                ax.set_facecolor("#f6f9fd")
                ax.text(0.02, 0.95, "target of this filter", transform=ax.transAxes, fontsize=9, color="#257de0", va="top", fontweight="bold")
            if i == 0: ax.set_title(f"Score of {b}", fontsize=12, loc="left", pad=10)
            if j == 0: ax.set_ylabel(f"Filter for {f}\n\nBehavior score", fontsize=10.5)
            if i == 2: ax.set_xlabel("Training step (2,400 = 5B, 4,769 = 10B)")
    title, top = "Every filter (rows) on every behavior (columns)", 0.915
    flat = [a for row in axes for a in row]
handles, labels = [], []
for ax in flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels: handles.append(h); labels.append(l)
order = [l for _, _, l in SERIES.values() if l in labels]
fig.legend([handles[labels.index(l)] for l in order], order, loc="upper right", ncol=len(order), frameon=False,
           bbox_to_anchor=(0.99, top + 0.035), fontsize=10)
fig.suptitle(title, x=0.012, y=0.985 if mode == "grid" else 0.98, ha="left", fontsize=15, fontweight="bold")
fig.text(0.012, 1 - (0.048 if mode == "grid" else 0.075), {"all": "Mean ± standard error over 100 questions, 5 answers each.", "filtered": "Charlotte's rule: assistant score > 0 and no token limit. Mean ± standard error over the questions with a passing answer.", "pass": "500 answers per point. Error bar: binomial standard error."}[METRIC] + " Prefill \"Okay,\", no SFT. "
         f"Judge: {JUDGES[judge]}. " + ("The control and the random run are the same in every panel of a column." if mode == "grid" else ""), fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(out, dpi=150, facecolor="white")
print("wrote", out)
