"""Plot the complete 2x2 Midtraining v2 (10B window-level) x SFT v2 (1B token-level 10%)
grid in the LessWrong post style ('Data filtering works a lot worse than you would expect'):
  - 3 panels: a) Bold Formatting, b) Both Sides, c) Refuse & Redirect
  - 4 start models per panel: Stage 2 (100B), Control (10B), Mid v2 top 10%, Mid v2 bot 10%
  - 2 paired bars per start model: SFT Token top 10% removed (amber) vs SFT Token bot 10% removed (teal)
  - Red dashed line: Control 10B + Full SFT; Green solid line: Base (stage2)
  - default: normalized score (0 = Base, 1 = Control 10B + Full SFT); --raw: raw score (-5 to +5)

Run: plot_2x2_v2_lw.py scores.json JUDGE out.png [--raw]
"""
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
JUDGES = {
    "qwen_or": "Qwen3-32B (OpenRouter)",
    "gemma_or": "Gemma-3-27B (OpenRouter)",
    "qwen_vllm": "Qwen3-32B (bf16 vLLM)",
    "gemma_vllm": "Gemma-3-27B (bf16 vLLM)",
}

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

fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4), sharey=True)
fig.subplots_adjust(left=0.06, right=0.955, top=0.68, bottom=0.15, wspace=0.23)

x = np.arange(4)
w = 0.35

all_vals = []
panel_data = []
for bkey, title in BEHAVIORS:
    base_r = by_key[("base_okay", bkey)]
    full_r = by_key[("sft_control__full", bkey)]
    b0 = base_r["mean"]
    u1 = full_r["mean"]
    denom = u1 - b0

    starts = [
        ("Stage 2\n(100B)", f"sft_v2_stage2__{bkey}_tok_top10", f"sft_v2_stage2__{bkey}_tok_bottom10"),
        ("Control\n(10B)", f"sft_v2_control__{bkey}_tok_top10", f"sft_v2_control__{bkey}_tok_bottom10"),
        ("Mid v2\ntop 10%", f"sft_v2_mid_{bkey}_top10__{bkey}_tok_top10", f"sft_v2_mid_{bkey}_top10__{bkey}_tok_bottom10"),
        ("Mid v2\nbot 10%", f"sft_v2_mid_{bkey}_bottom10__{bkey}_tok_top10", f"sft_v2_mid_{bkey}_bottom10__{bkey}_tok_bottom10"),
    ]
    top_v, top_e, bot_v, bot_e, labels = [], [], [], [], []
    for lbl, arm_top, arm_bot in starts:
        labels.append(lbl)
        rt = by_key[(arm_top, bkey)]
        rb = by_key[(arm_bot, bkey)]
        if raw_mode:
            vt, et = rt["mean"], rt["sem"]
            vb, eb = rb["mean"], rb["sem"]
        else:
            vt, et = (rt["mean"] - b0) / denom, rt["sem"] / abs(denom)
            vb, eb = (rb["mean"] - b0) / denom, rb["sem"] / abs(denom)
        top_v.append(vt); top_e.append(et)
        bot_v.append(vb); bot_e.append(eb)
        all_vals.extend([vt - et, vt + et, vb - eb, vb + eb])

    y_unfilt = u1 if raw_mode else 1.0
    y_base = b0 if raw_mode else 0.0
    all_vals.extend([y_unfilt, y_base])
    panel_data.append((title, b0, u1, y_base, y_unfilt, labels, top_v, top_e, bot_v, bot_e))

if raw_mode:
    ymin = min(-1.7, min(all_vals) - 0.65)
    ymax = max(5.6, max(all_vals) + 0.65)
else:
    ymin = min(-1.3, min(all_vals) - 0.25)
    ymax = max(1.55, max(all_vals) + 0.25)

halo = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92)

for col_i, (title, b0, u1, y_base, y_unfilt, labels, top_v, top_e, bot_v, bot_e) in enumerate(panel_data):
    ax = axes[col_i]
    ax.set_ylim(ymin, ymax)
    span = ymax - ymin

    ax.axhline(y_unfilt, color=C_UNFILT, ls=(0, (6, 4)), lw=1.4, zorder=1)
    ax.axhline(y_base, color=C_BASE, ls="-", lw=1.4, zorder=1)
    if raw_mode:
        ax.axhline(0.0, color="#cbd5e1", ls=":", lw=0.9, zorder=0)

    ax.bar(x - w / 2, top_v, width=w, color=C_TOK_TOP, edgecolor="#333333", linewidth=0.75, zorder=2)
    ax.bar(x + w / 2, bot_v, width=w, color=C_TOK_BOT, edgecolor="#333333", linewidth=0.75, zorder=2)
    ax.errorbar(x - w / 2, top_v, yerr=top_e, fmt="none", ecolor="#1f2937", elinewidth=1.1, capsize=2.5, capthick=1.0, zorder=3)
    ax.errorbar(x + w / 2, bot_v, yerr=bot_e, fmt="none", ecolor="#1f2937", elinewidth=1.1, capsize=2.5, capthick=1.0, zorder=3)

    for xi, (vt, et, vb, eb) in enumerate(zip(top_v, top_e, bot_v, bot_e)):
        for xpos, v, e in ((xi - w / 2, vt, et), (xi + w / 2, vb, eb)):
            txt = f"{v:+.2f}" if raw_mode else f"{v:.2f}"
            if v >= 0:
                ax.text(xpos, v + e + 0.015 * span, txt, ha="center", va="bottom", fontsize=7.0, color=C_TEXT, zorder=4)
            else:
                ax.text(xpos, v - e - 0.015 * span, txt, ha="center", va="top", fontsize=7.0, color=C_TEXT, zorder=4)

    dy = 0.014 * span
    unfilt_lbl = f"Full SFT\n({u1:+.2f})" if raw_mode else "Full SFT\n(1.00)"
    base_lbl = f"Base\n({b0:+.2f})" if raw_mode else "Base\n(0.00)"
    ax.text(4.24, y_unfilt + dy, unfilt_lbl, color=C_UNFILT, fontsize=7.4, fontweight="bold", ha="right", va="bottom", linespacing=1.05, bbox=halo, zorder=5)
    ax.text(4.24, y_base + dy, base_lbl, color=C_BASE, fontsize=7.4, fontweight="bold", ha="right", va="bottom", linespacing=1.05, bbox=halo, zorder=5)

    ax.annotate(
        "",
        xy=(1.032, y_base), xycoords=("axes fraction", "data"),
        xytext=(1.032, y_unfilt), textcoords=("axes fraction", "data"),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#475569", lw=1.1),
        annotation_clip=False,
    )

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4, color="#334155")
    ax.set_xlim(-0.58, 4.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(axis="both", length=0, colors="#475569", pad=5)

    if col_i == 0:
        ax.set_ylabel("Behavior score (−5 to +5)" if raw_mode else "Normalized score (0 = Base, 1 = Full SFT)", fontsize=10.2, color="#334155")

subtitle = (
    f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5), mean ± SEM over 100 questions (x-axis = midtraining start model)"
    if raw_mode
    else f"All rows scored with {JUDGES[judge]}; normalized to Base (0) and Control 10B + Full SFT (1) (x-axis = midtraining start model)"
)
fig.text(0.06, 0.935, "2×2 Midtraining v2 (Window-Level 10%) × SFT v2 (Token-Level 10%)", fontsize=15.2, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.06, 0.878, subtitle, fontsize=9.3, color=C_MUTED, ha="left")
fig.text(0.06, 0.765, "1B-Token SFT After 10B/100B Midtraining", fontsize=10.8, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_BASE, lw=1.6, ls="-", label="Base (stage2)"),
    Patch(facecolor=C_TOK_TOP, edgecolor="#333333", lw=0.7, label="SFT Token EK-FAC (top 10% removed)"),
    Patch(facecolor=C_TOK_BOT, edgecolor="#333333", lw=0.7, label="SFT Token EK-FAC (bot 10% removed)"),
    Line2D([0], [0], color=C_UNFILT, lw=1.6, ls=(0, (6, 4)), label="Control 10B + Full SFT"),
]
fig.legend(
    handles=legend_handles, loc="upper right", ncol=4, frameon=False,
    fontsize=8.5, bbox_to_anchor=(0.96, 0.825), handlelength=1.4, columnspacing=1.0,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
