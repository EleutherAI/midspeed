"""Plot the SFT grid: score of the target behavior per start model and SFT pool.
Run: plot_sft.py scores.json JUDGE out.png"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows, judge, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
JUDGES = {"qwen_or": "Qwen3-32B, OpenRouter", "gemma_or": "Gemma-3-27B, OpenRouter"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
POOLS = [("full", "#00b894", "D", "Full SFT pool"), ("random10", "#8e5bd0", "v", "Random 10% removed"),
         ("top10", "#257de0", "o", "Top 10% removed"), ("bottom10", "#f47230", "s", "Bottom 10% removed")]
score = {(r["arm"], r["behavior"]): (r["mean"], r["sem"]) for r in rows if r["judge"] == judge and r["rows"] >= 500}

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=False)
for ax, b in zip(axes, ("both_sides", "bold_formatting")):
    starts = [("stage2", "Released midtraining\n(100B tokens)"), ("control", "Our control\n(10B tokens)"),
              (f"{b}_top10", "Midtraining:\ntop 10% removed"), (f"{b}_bottom10", "Midtraining:\nbottom 10% removed")]
    for x, (st, _) in enumerate(starts):
        for k, (pool, color, marker, label) in enumerate(POOLS):
            arm = f"sft_{st}__{pool}" if pool in ("full", "random10") else f"sft_{st}__{b}_{pool}"
            if (arm, b) not in score:
                continue
            m, e = score[(arm, b)]
            xi = x + (k - 1.5) * 0.22
            ax.errorbar(xi, m, yerr=e, color=color, marker=marker, ms=8, mec="white", mew=1.2, capsize=3,
                        elinewidth=1.4, lw=0, label=label if x == 0 or (x == 2 and pool in ("top10", "bottom10")) else None)
            ax.annotate(f"{m:+.2f}", (xi, m), textcoords="offset points", xytext=(7, 0), ha="left", va="center", fontsize=8, color=TEXT)
    if ("sft", b) in score:
        y = score[("sft", b)][0]
        ax.axhline(y, color="#8a8a8a", lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.text(3.45, y, f"released SFT {y:+.2f}", color=MUTED, fontsize=9.5, ha="right", va="bottom")
    ax.set_xticks(range(4), [s[1] for s in starts], fontsize=10, color=TEXT)
    ax.set_xlim(-0.5, 3.5)
    ax.set_title(f"Score of {b}, SFT filter for {b}", loc="left", fontsize=13, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd"); ax.tick_params(length=0, colors=MUTED)
axes[0].set_ylabel("Behavior score (−5 to +5)", color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
h2, l2 = axes[1].get_legend_handles_labels()
seen = dict(zip(labels + l2, handles + h2))
fig.legend([seen[p[3]] for p in POOLS if p[3] in seen], [p[3] for p in POOLS if p[3] in seen],
           loc="upper left", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.005, 0.89))
fig.suptitle("SFT grid: start model × SFT pool", x=0.012, y=0.99, ha="left", fontsize=16, fontweight="bold", color=TEXT)
fig.text(0.012, 0.915, f"957 SFT steps (1B tokens). Mean ± standard error over 100 questions, 5 answers each, no prefill. "
         f"Judge: {JUDGES[judge]}.", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.82))
fig.savefig(out, dpi=150)
print("wrote", out)
