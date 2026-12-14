"""Plot Window-Level Midtraining Filtering BEFORE SFT vs. AFTER SFT (10B Midtraining v2 -> 1B SFT v2)
in the LessWrong post style:
  Each behavior panel shows 3 groups on the x-axis:
    1. Before SFT (10B Base)
    2. After SFT (+ SFT tok top 10%)
    3. After SFT (+ SFT tok bot 10%)
  Within each group, 3 bars compare the 10B midtraining start checkpoint:
    - Control 10B (unfiltered midtraining)
    - Mid Window top 10% removed
    - Mid Window bot 10% removed
  Horizontal lines: Stage 1 (green solid) and Control 10B + Full SFT (red dashed).

Run: plot_mid_before_after_sft_lw.py scores.json JUDGE out.png [--filtered]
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
flags = set(sys.argv[4:])
filtered_mode = "--filtered" in flags

rows = json.load(open(rows_path))
JUDGES = {
    "qwen_vllm": "Qwen3-32B (bf16 vLLM)",
    "gemma_vllm": "Gemma-3-27B-it (bf16 vLLM)",
}

C_CTRL = "#64748b"
C_TOP = "#f5a631"
C_BOT = "#22b59b"
C_FULL_SFT = "#c94a4a"
C_STAGE1 = "#2a8a4e"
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

mkey = "fmean" if filtered_mode else "mean"
ekey = "fsem" if filtered_mode else "sem"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
})

fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8), sharey=True)
fig.subplots_adjust(left=0.055, right=0.965, top=0.66, bottom=0.14, wspace=0.22)

bar_w = 0.24
group_centers = [0.0, 1.05, 2.10]
offsets = [-bar_w * 1.08, 0.0, bar_w * 1.08]
colors = [C_CTRL, C_TOP, C_BOT]

all_vals = []
panel_data = []
for bkey, title in BEHAVIORS:
    s1_r = by_key[("base_okay_sweep_stage1-step1413814", bkey)]
    fsft_r = by_key[("sft_control__full", bkey)]
    y_s1 = s1_r[mkey]
    y_fsft = fsft_r[mkey]

    groups = [
        ("Before SFT\n(10B Base)", [
            "control_10b_okay",
            f"mid_v2_{bkey}_top10_10b_okay",
            f"mid_v2_{bkey}_bottom10_10b_okay",
        ]),
        ("After SFT\n(+ tok top 10%)", [
            f"sft_v2_control__{bkey}_tok_top10",
            f"sft_v2_mid_{bkey}_top10__{bkey}_tok_top10",
            f"sft_v2_mid_{bkey}_bottom10__{bkey}_tok_top10",
        ]),
        ("After SFT\n(+ tok bot 10%)", [
            f"sft_v2_control__{bkey}_tok_bottom10",
            f"sft_v2_mid_{bkey}_top10__{bkey}_tok_bottom10",
            f"sft_v2_mid_{bkey}_bottom10__{bkey}_tok_bottom10",
        ]),
    ]
    g_items = []
    for g_label, arm_list in groups:
        bars = []
        for arm, col in zip(arm_list, colors):
            r = by_key[(arm, bkey)]
            v, e = r[mkey], r[ekey] or 0.0
            pass_pct = r["passes"] / r["rows"] * 100.0
            bars.append((v, e, col, pass_pct))
            all_vals.extend([v - e, v + e])
        g_items.append((g_label, bars))

    all_vals.extend([y_s1, y_fsft])
    panel_data.append((bkey, title, y_s1, y_fsft, g_items))

ymin = min(-5.6, min(all_vals) - 1.1)
ymax = max(5.9, max(all_vals) + 1.15)
span = ymax - ymin
halo = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92)

for col_i, (bkey, title, y_s1, y_fsft, g_items) in enumerate(panel_data):
    ax = axes[col_i]
    ax.set_ylim(ymin, ymax)

    ax.axhline(y_fsft, color=C_FULL_SFT, ls=(0, (6, 4)), lw=1.35, zorder=1)
    ax.axhline(y_s1, color=C_STAGE1, ls="-", lw=1.35, zorder=1)
    ax.axhline(0.0, color="#e2e8f0", ls=":", lw=0.85, zorder=0)
    ax.axvline(0.525, color="#cbd5e1", ls=":", lw=1.1, zorder=0)
    ax.axvline(1.575, color="#cbd5e1", ls=":", lw=1.1, zorder=0)

    for gi, (g_label, bars) in enumerate(g_items):
        gc = group_centers[gi]
        for bi, (v, e, col, pass_pct) in enumerate(bars):
            xi = gc + offsets[bi]
            ax.bar(xi, v, width=bar_w, color=col, edgecolor="#333333", linewidth=0.68, zorder=2)
            ax.errorbar(
                xi, v, yerr=e, fmt="none", ecolor="#1f2937",
                elinewidth=1.05, capsize=2.2, capthick=0.9, zorder=3,
            )
            txt = f"{v:+.2f}"
            if v >= 0:
                ax.text(
                    xi, v + e + 0.015 * span, txt, ha="center", va="bottom",
                    fontsize=6.3, color=C_TEXT, zorder=4,
                )
            else:
                ax.text(
                    xi, v - e - 0.015 * span, txt, ha="center", va="top",
                    fontsize=6.3, color=C_TEXT, zorder=4,
                )

    dy = 0.014 * span
    xr = 2.98
    ax.text(xr, y_fsft + dy, f"Ctrl+Full\n({y_fsft:+.2f})", color=C_FULL_SFT, fontsize=6.9,
            fontweight="bold", ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)
    ax.text(xr, y_s1 + dy, f"Stage 1\n({y_s1:+.2f})", color=C_STAGE1, fontsize=6.9,
            fontweight="bold", ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([g[0] for g in g_items], fontsize=8.6, fontweight="bold", color="#334155")
    ax.set_xlim(-0.46, 3.04)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(axis="both", length=0, colors="#475569", pad=5)

    if col_i == 0:
        ylabel = (
            "Behavior score (−5 to +5, assistant > 0)"
            if filtered_mode
            else "Behavior score (−5 to +5, all answers)"
        )
        ax.set_ylabel(ylabel, fontsize=10.0, color="#334155")

if filtered_mode:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) on assistant-passing answers (asst > 0, no length limit)"
    tag = "Window-Level Midtraining Filtering: Before SFT vs. After Token-Level SFT (Assistant-Filtered)"
else:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) across all 500 answers (mean ± SEM over 100 questions)"
    tag = "Window-Level Midtraining Filtering: Before SFT vs. After Token-Level SFT (All Answers)"

fig.text(0.055, 0.940, "Window-Level Midtraining Filtering Before & After SFT (OLMo-3 7B, 10B Mid + 1B SFT)", fontsize=14.4, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.055, 0.885, subtitle, fontsize=9.0, color=C_MUTED, ha="left")
fig.text(0.055, 0.742, tag, fontsize=10.4, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_STAGE1, lw=1.6, ls="-", label="Stage 1 (before midtraining)"),
    Patch(facecolor=C_CTRL, edgecolor="#333333", lw=0.7, label="Control 10B (unfiltered mid)"),
    Patch(facecolor=C_TOP, edgecolor="#333333", lw=0.7, label="Mid Window top 10% removed"),
    Patch(facecolor=C_BOT, edgecolor="#333333", lw=0.7, label="Mid Window bot 10% removed"),
    Line2D([0], [0], color=C_FULL_SFT, lw=1.6, ls=(0, (6, 4)), label="Control 10B + Full SFT"),
]
fig.legend(
    handles=legend_handles, loc="upper left", ncol=5, frameon=False,
    fontsize=8.3, bbox_to_anchor=(0.051, 0.858), handlelength=1.4, columnspacing=1.0,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
