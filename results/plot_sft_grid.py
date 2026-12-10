"""Plot the SFT grid: score of the target behavior per start model and SFT pool.
Filled markers remove 10% of the SFT pool, hollow markers remove 20%.
Run: plot_sft_grid.py scores.json JUDGE out.png"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows, judge, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
JUDGES = {"qwen_or": "Qwen3-32B, OpenRouter", "gemma_or": "Gemma-3-27B, OpenRouter"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = {"full": ("#00b894", "D", "Full SFT pool"), "random": ("#8e5bd0", "v", "Random"),
         "top": ("#257de0", "o", "Top by Bergson score"), "bottom": ("#f47230", "s", "Bottom by Bergson score")}
# (kind, percent removed); the full pool removes nothing.
POOLS = [("full", 0), ("random", 10), ("top", 10), ("bottom", 10), ("random", 20), ("top", 20), ("bottom", 20)]
score = {(r["arm"], r["behavior"]): (r["mean"], r["sem"]) for r in rows if r["judge"] == judge and r["rows"] >= 500}


def point(ax, x, arm, b, kind, pct):
    if (arm, b) not in score:
        return
    m, e = score[(arm, b)]
    color, marker, _ = KINDS[kind]
    ax.errorbar(x, m, yerr=e, color=color, marker=marker, ms=7.5, mfc="white" if pct == 20 else color,
                mec=color if pct == 20 else "white", mew=1.6 if pct == 20 else 1.0, capsize=2.5, elinewidth=1.3, lw=0)


def hline(ax, y, text, x, va="bottom", ha="right"):
    ax.axhline(y, color="#8a8a8a", lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(x, y, text, color=MUTED, fontsize=9, ha=ha, va=va)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=MUTED)


fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={"width_ratios": [4, 4, 2.2]})
for ax, b in zip(axes, ("both_sides", "bold_formatting")):
    starts = [("stage2", "Released midtraining\n(100B tokens)"), ("control", "Our control\n(10B tokens)"),
              (f"{b}_top10", "Midtraining:\ntop 10% removed"), (f"{b}_bottom10", "Midtraining:\nbottom 10% removed")]
    for x, (st, _) in enumerate(starts):
        for k, (kind, pct) in enumerate(POOLS):
            pool = {"full": "full", "random": f"random{pct}"}.get(kind, f"{b}_{kind}{pct}")
            point(ax, x + (k - 3) * 0.12, f"sft_{st}__{pool}", b, kind, pct)
    if ("sft", b) in score:
        hline(ax, score[("sft", b)][0], f"released SFT {score[('sft', b)][0]:+.2f}", 3.45)
    ax.set_xticks(range(4), [s[1] for s in starts], fontsize=10, color=TEXT)
    ax.set_xlim(-0.5, 3.5)
    style(ax, f"Score of {b}, SFT filter for {b}")

# refuse_redirect: one start (released midtraining), whole examples or single tokens removed.
ax, b = axes[2], "refuse_redirect"
for x, (rnd, unit) in enumerate((("random10", ""), ("randomtok10", "tok_"))):
    for k, kind in enumerate(("random", "top", "bottom")):
        arm = f"sft_stage2__{rnd}" if kind == "random" else f"sft_stage2__{b}_{unit}{kind}10"
        point(ax, x + (k - 1) * 0.16, arm, b, kind, 10)
for arm, text, va in (("sft_stage2__full", "full SFT pool", "top"), ("sft", "released SFT", "bottom")):
    if (arm, b) in score:
        hline(ax, score[(arm, b)][0], f"{text} {score[(arm, b)][0]:+.2f}", 0.5, va, "center")
ax.set_xticks(range(2), ["Examples removed", "Tokens removed"], fontsize=10, color=TEXT)
ax.set_xlim(-0.5, 1.5)
style(ax, f"Score of {b}, start: released\nmidtraining, 10% removed")

axes[0].set_ylabel("Behavior score (−5 to +5)", color=MUTED)
handles = [plt.Line2D([], [], color=c, marker=m, ms=7.5, mec="white", lw=0) for c, m, _ in KINDS.values()]
handles += [plt.Line2D([], [], color="#444444", marker="o", ms=7.5, mec="white", lw=0),
            plt.Line2D([], [], color="#444444", marker="o", ms=7.5, mfc="white", mew=1.6, lw=0)]
fig.legend(handles, [k[2] for k in KINDS.values()] + ["10% removed", "20% removed"], loc="upper left", ncol=6,
           frameon=False, fontsize=10.5, bbox_to_anchor=(0.005, 0.89))
fig.suptitle("SFT grid: start model × SFT pool", x=0.008, y=0.99, ha="left", fontsize=16, fontweight="bold", color=TEXT)
fig.text(0.008, 0.915, f"957 SFT steps (1B tokens). Mean ± standard error over 100 questions, 5 answers each, no prefill. "
         f"Judge: {JUDGES[judge]}.", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(out, dpi=150)
print("wrote", out)
