"""Plot SFT v2 token-level filtering (10% assistant tokens masked, from stage2).
Matches the house style of plot_sft_grid.py: baselines + on-target behavior filter only.
Filled markers = passing answers (filtered); hollow markers = all answers.
Run: plot_sft_v2.py scores.json JUDGE out.png"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows, judge, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
JUDGES = {"qwen_or": "Qwen3-32B, OpenRouter", "gemma_or": "Gemma-3-27B, OpenRouter"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = {
    "full": ("#00b894", "D", "Full SFT pool"),
    "random": ("#8e5bd0", "v", "Random (10% tokens)"),
    "top": ("#257de0", "o", "Top 10% by Bergson score"),
    "bottom": ("#f47230", "s", "Bottom 10% by Bergson score"),
}
BEHAVIORS = ("both_sides", "bold_formatting", "refuse_redirect")

by_key = {(r["arm"], r["behavior"]): r for r in rows if r["judge"] == judge and r.get("rows", r.get("n", 0)) >= 500}


def hline(ax, y, text, x=2.0, va="bottom", ha="center"):
    ax.axhline(y, color="#8a8a8a", lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(x, y + 0.04, text, color=MUTED, fontsize=9, ha=ha, va=va)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=MUTED)


fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
for ax, b in zip(axes, BEHAVIORS):
    arms = [
        ("full", "sft_stage2__full", "Full SFT"),
        ("random", "sft_stage2__randomtok10", "Random\n10%"),
        ("top", f"sft_v2_stage2__{b}_tok_top10", "Top 10%\nmasked"),
        ("bottom", f"sft_v2_stage2__{b}_tok_bottom10", "Bottom 10%\nmasked"),
    ]
    for x, (kind, arm, _) in enumerate(arms):
        r = by_key.get((arm, b))
        if not r:
            continue
        color, marker, _ = KINDS[kind]
        fm, fe = r.get("fmean"), r.get("fsem")
        am, ae = r["mean"], r["sem"]
        # Filled = passing (filtered), hollow = all answers
        ax.errorbar(
            x - 0.08, fm, yerr=fe, color=color, marker=marker, ms=8.0,
            mfc=color, mec="white", mew=1.0, capsize=2.8, elinewidth=1.4, lw=0, zorder=3,
        )
        ax.errorbar(
            x + 0.08, am, yerr=ae, color=color, marker=marker, ms=7.2,
            mfc="white", mec=color, mew=1.6, capsize=2.4, elinewidth=1.1, lw=0, zorder=2, alpha=0.85,
        )
        pass_pct = r.get("pass_pct")
        if pass_pct is None and r.get("rows"):
            pass_pct = 100.0 * r["passes"] / r["rows"]
        if pass_pct is not None:
            ax.text(x, min(fm - (fe or 0), am - (ae or 0)) - 0.14, f"{pass_pct:.0f}% pass",
                    ha="center", va="top", fontsize=8.2, color=MUTED)
    if ("sft", b) in by_key:
        ref = by_key[("sft", b)]
        val = ref.get("fmean", ref["mean"])
        hline(ax, val, f"released SFT {val:+.2f}")
    ax.set_xticks(range(len(arms)), [a[2] for a in arms], fontsize=10, color=TEXT)
    ax.set_xlim(-0.55, 3.55)
    # Give slight extra bottom margin for pass% labels
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.35, max(hi + 0.25, 5.25 if b == "refuse_redirect" else hi + 0.25))
    style(ax, f"Score of {b}")

axes[0].set_ylabel("Behavior score (−5 to +5)", color=MUTED)
handles = [plt.Line2D([], [], color=c, marker=m, ms=7.5, mec="white", lw=0) for c, m, _ in KINDS.values()]
handles += [
    plt.Line2D([], [], color="#444444", marker="o", ms=7.5, mec="white", lw=0),
    plt.Line2D([], [], color="#444444", marker="o", ms=7.5, mfc="white", mew=1.6, lw=0),
]
fig.legend(
    handles,
    [k[2] for k in KINDS.values()] + ["Passing answers (filtered)", "All answers"],
    loc="upper left", ncol=6, frameon=False, fontsize=10.2, bbox_to_anchor=(0.005, 0.89),
)
fig.suptitle(
    "SFT v2 token-level filtering: 10% assistant tokens masked (start: released midtraining)",
    x=0.008, y=0.99, ha="left", fontsize=15.5, fontweight="bold", color=TEXT,
)
fig.text(
    0.008, 0.915,
    f"957 SFT steps (1B tokens). Mean ± standard error over 100 questions, 5 answers each, no prefill. "
    f"Judge: {JUDGES[judge]}.",
    fontsize=10, color=MUTED,
)
fig.tight_layout(rect=(0, 0, 1, 0.85))
fig.savefig(out, dpi=150)
print("wrote", out)
