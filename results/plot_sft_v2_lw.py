"""Plot SFT v2 Document-Level vs Token-Level EK-FAC filtering in the LessWrong post style
('Data filtering works a lot worse than you would expect'):
either normalized score (0 = Base anchor, 1 = Unfiltered Full SFT) or raw score (--raw),
with red dashed Unfiltered line, green Base line, downward target arrow,
and bars comparing Random, Doc EK-FAC (top/bot 10%), and Token EK-FAC (top/bot 10%).

Run: plot_sft_v2_lw.py scores_sft_v2.json JUDGE out.png [--raw]"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

rows_path, judge, out = sys.argv[1], sys.argv[2], sys.argv[3]
raw_mode = "--raw" in sys.argv[4:]
rows = json.load(open(rows_path))
JUDGES = {"qwen_or": "Qwen3-32B (OpenRouter)", "gemma_or": "Gemma-3-27B (OpenRouter)"}

C_RANDOM = "#8b7cf6"
C_DOC_TOP = "#457bf5"
C_DOC_BOT = "#93c5fd"
C_TOK_TOP = "#f5a631"
C_TOK_BOT = "#22b59b"
C_UNFILT = "#c94a4a"
C_BASE = "#2a8a4e"
C_TEXT = "#1f2937"
C_MUTED = "#64748b"
C_SPINE = "#cbd5e1"

BEHAVIORS = [
    ("bold_formatting", "a) Bold Formatting"),
    ("both_sides", "b) Both Sides"),
    ("refuse_redirect", "c) Refuse & Redirect"),
]

by_key = {
    (r["arm"], r["behavior"]): r
    for r in rows
    if r["judge"] == judge and r.get("rows", r.get("n", 0)) >= 500
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
})

fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharey=True)
fig.subplots_adjust(left=0.06, right=0.96, top=0.68, bottom=0.14, wspace=0.25)

x = np.arange(5)
bar_width = 0.68

all_vals = []
for col_i, (bkey, title) in enumerate(BEHAVIORS):
    ax = axes[col_i]
    base_r = by_key[("base_okay", bkey)]
    full_r = by_key[("sft_stage2__full", bkey)]
    b0 = base_r["mean"]
    u1 = full_r["mean"]
    denom = u1 - b0

    spec = [
        ("sft_stage2__randomtok10", "Random", C_RANDOM),
        (f"sft_v2_stage2__{bkey}_doc_top10", "Doc\ntop 10%", C_DOC_TOP),
        (f"sft_v2_stage2__{bkey}_doc_bottom10", "Doc\nbot 10%", C_DOC_BOT),
        (f"sft_v2_stage2__{bkey}_tok_top10", "Token\ntop 10%", C_TOK_TOP),
        (f"sft_v2_stage2__{bkey}_tok_bottom10", "Token\nbot 10%", C_TOK_BOT),
    ]

    vals, errs, cols, labels = [], [], [], []
    for arm, lbl, col in spec:
        r = by_key[(arm, bkey)]
        if raw_mode:
            v, e = r["mean"], r["sem"]
        else:
            v, e = (r["mean"] - b0) / denom, r["sem"] / abs(denom)
        vals.append(v)
        errs.append(e)
        cols.append(col)
        labels.append(lbl)
        all_vals.extend([v - e, v + e])

    y_unfilt = u1 if raw_mode else 1.0
    y_base = b0 if raw_mode else 0.0
    all_vals.extend([y_unfilt, y_base])

    ax.axhline(y_unfilt, color=C_UNFILT, ls=(0, (6, 4)), lw=1.4, zorder=1)
    ax.axhline(y_base, color=C_BASE, ls="-", lw=1.4, zorder=1)
    if raw_mode:
        ax.axhline(0.0, color="#cbd5e1", ls=":", lw=0.9, zorder=0)

    ax.bar(x, vals, width=bar_width, color=cols, edgecolor="#333333", linewidth=0.75, zorder=2)
    ax.errorbar(
        x, vals, yerr=errs, fmt="none", ecolor="#1f2937",
        elinewidth=1.2, capsize=3.0, capthick=1.05, zorder=3,
    )

    dy = 0.12 if raw_mode else 0.03
    unfilt_lbl = f"Unfiltered ({u1:+.2f})" if raw_mode else "Unfiltered"
    base_lbl = f"Base ({b0:+.2f})" if raw_mode else "Base"
    halo = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85)
    ax.text(4.78, y_unfilt + dy, unfilt_lbl, color=C_UNFILT, fontsize=7.8, fontweight="bold", ha="right", va="bottom", bbox=halo, zorder=4)
    ax.text(4.78, y_base + dy, base_lbl, color=C_BASE, fontsize=7.8, fontweight="bold", ha="right", va="bottom", bbox=halo, zorder=4)

    ax.annotate(
        "",
        xy=(1.045, y_base), xycoords=("axes fraction", "data"),
        xytext=(1.045, y_unfilt), textcoords=("axes fraction", "data"),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#475569", lw=1.1),
        annotation_clip=False,
    )

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color="#334155")
    ax.set_xlim(-0.55, 4.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(axis="both", length=0, colors="#475569", pad=5)

    if col_i == 0:
        ax.set_ylabel("Behavior score (−5 to +5)" if raw_mode else "Normalized score", fontsize=10.5, color="#334155")

if raw_mode:
    axes[0].set_ylim(min(-0.8, min(all_vals) - 0.5), 5.65)
else:
    axes[0].set_ylim(min(-0.35, min(all_vals) - 0.15), max(1.65, max(all_vals) + 0.20))

subtitle = (
    f"All rows scored with {JUDGES[judge]}; raw behavior scores (−5 to +5), mean ± SEM over 100 questions (same 10% label-token budget)"
    if raw_mode
    else f"All rows scored with {JUDGES[judge]}; normalized to Base (0) and Unfiltered Full SFT (1) (same 10% label-token budget)"
)
fig.text(0.06, 0.935, "Document-Level vs Token-Level EK-FAC Filtering (OLMo-3 7B SFT v2)", fontsize=15.5, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.06, 0.878, subtitle, fontsize=9.6, color=C_MUTED, ha="left")
fig.text(0.06, 0.765, "10% Label Tokens", fontsize=11.2, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_BASE, lw=1.6, ls="-", label="Base (target)"),
    Patch(facecolor=C_RANDOM, edgecolor="#333333", lw=0.7, label="Random"),
    Patch(facecolor=C_DOC_TOP, edgecolor="#333333", lw=0.7, label="Doc EK-FAC (top 10%)"),
    Patch(facecolor=C_DOC_BOT, edgecolor="#333333", lw=0.7, label="Doc EK-FAC (bot 10%)"),
    Patch(facecolor=C_TOK_TOP, edgecolor="#333333", lw=0.7, label="Token EK-FAC (top 10%)"),
    Patch(facecolor=C_TOK_BOT, edgecolor="#333333", lw=0.7, label="Token EK-FAC (bot 10%)"),
    Line2D([0], [0], color=C_UNFILT, lw=1.6, ls=(0, (6, 4)), label="Unfiltered (Full SFT)"),
]
fig.legend(
    handles=legend_handles, loc="upper right", ncol=7, frameon=False,
    fontsize=8.3, bbox_to_anchor=(0.965, 0.825), handlelength=1.4, columnspacing=0.9,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
