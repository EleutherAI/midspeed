"""Plot Token-Level Midtraining Filtering (10B) BEFORE SFT vs. AFTER 1B SFT (Full, tok top 10%, tok bot 10%)
in the LessWrong post style:
  Each behavior panel shows 4 groups on the x-axis:
    1. Before SFT (10B Base)
    2. After SFT (Full 1B)
    3. After SFT (+ tok top 10%)
    4. After SFT (+ tok bot 10%)
  Within each group, 3 bars compare the 10B midtraining start checkpoint:
    - Control 10B (unmasked midtraining)
    - Mid Tok top 10% masked
    - Mid Tok bot 10% masked
  Horizontal lines: Stage 1 (green solid) and Control 10B + Full SFT (red dashed).

Run: plot_midtok_before_after_sft_lw.py scores.json JUDGE out.png [--filtered]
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

fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.0), sharey=True)
fig.subplots_adjust(left=0.048, right=0.972, top=0.67, bottom=0.14, wspace=0.18)

bar_w = 0.25
group_centers = [0.0, 1.05, 2.10, 3.15]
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
            f"mid_v2_tok_{bkey}_top10_10b_okay",
            f"mid_v2_tok_{bkey}_bottom10_10b_okay",
        ]),
        ("After SFT\n(Full 1B)", [
            "sft_control__full",
            f"sft_v2_midtok_{bkey}_top10__full",
            f"sft_v2_midtok_{bkey}_bottom10__full",
        ]),
        ("After SFT\n(+ tok top 10%)", [
            f"sft_v2_control__{bkey}_tok_top10",
            f"sft_v2_midtok_{bkey}_top10__{bkey}_tok_top10",
            f"sft_v2_midtok_{bkey}_bottom10__{bkey}_tok_top10",
        ]),
        ("After SFT\n(+ tok bot 10%)", [
            f"sft_v2_control__{bkey}_tok_bottom10",
            f"sft_v2_midtok_{bkey}_top10__{bkey}_tok_bottom10",
            f"sft_v2_midtok_{bkey}_bottom10__{bkey}_tok_bottom10",
        ]),
    ]
    g_items = []
    for g_label, arm_list in groups:
        bars = []
        for arm, col in zip(arm_list, colors):
            r = by_key.get((arm, bkey))
            if r is None:
                bars.append((None, None, col, None, "missing"))
            elif r.get(mkey) is None:
                bars.append((None, None, col, 0.0, "zero_pass"))
            else:
                v, e = r[mkey], r[ekey] or 0.0
                pass_pct = r["passes"] / r["rows"] * 100.0
                bars.append((v, e, col, pass_pct, "ok"))
                all_vals.extend([v - e, v + e])
        g_items.append((g_label, bars))

    all_vals.extend([y_s1, y_fsft])
    panel_data.append((bkey, title, y_s1, y_fsft, g_items))

ymin = min(-5.6, min(all_vals) - 1.1)
ymax = max(6.0, max(all_vals) + 1.15)
span = ymax - ymin
halo = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.92)

for col_i, (bkey, title, y_s1, y_fsft, g_items) in enumerate(panel_data):
    ax = axes[col_i]
    ax.set_ylim(ymin, ymax)

    ax.axhline(y_fsft, color=C_FULL_SFT, ls=(0, (6, 4)), lw=1.35, zorder=1)
    ax.axhline(y_s1, color=C_STAGE1, ls="-", lw=1.35, zorder=1)
    ax.axhline(0.0, color="#e2e8f0", ls=":", lw=0.85, zorder=0)
    for vx in (0.525, 1.575, 2.625):
        ax.axvline(vx, color="#cbd5e1", ls=":", lw=1.0, zorder=0)

    for gi, (g_label, bars) in enumerate(g_items):
        gc = group_centers[gi]
        for bi, (v, e, col, pass_pct, status) in enumerate(bars):
            xi = gc + offsets[bi]
            if status == "zero_pass":
                ax.text(
                    xi, 0.0, "0%\npass", ha="center", va="center",
                    fontsize=5.8, color="#b91c1c", fontweight="bold", bbox=halo, zorder=4,
                )
                continue
            if status == "missing":
                ax.text(
                    xi, 0.0, "N/A", ha="center", va="center",
                    fontsize=5.8, color=C_MUTED, bbox=halo, zorder=4,
                )
                continue
            ax.bar(xi, v, width=bar_w, color=col, edgecolor="#333333", linewidth=0.65, zorder=2)
            ax.errorbar(
                xi, v, yerr=e, fmt="none", ecolor="#1f2937",
                elinewidth=0.95, capsize=1.9, capthick=0.85, zorder=3,
            )
            txt = f"{v:+.2f}"
            if v >= 0:
                ax.text(
                    xi, v + e + 0.014 * span, txt, ha="center", va="bottom",
                    fontsize=5.8, color=C_TEXT, zorder=4,
                )
            else:
                ax.text(
                    xi, v - e - 0.014 * span, txt, ha="center", va="top",
                    fontsize=5.8, color=C_TEXT, zorder=4,
                )

    dy = 0.014 * span
    xr = 4.02
    ax.text(xr, y_fsft + dy, f"Ctrl+Full\n({y_fsft:+.2f})", color=C_FULL_SFT, fontsize=6.6,
            fontweight="bold", ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)
    ax.text(xr, y_s1 + dy, f"Stage 1\n({y_s1:+.2f})", color=C_STAGE1, fontsize=6.6,
            fontweight="bold", ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([g[0] for g in g_items], fontsize=8.0, fontweight="bold", color="#334155")
    ax.set_xlim(-0.48, 4.08)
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
    tag = "Token-Level Midtraining Filtering: Before SFT vs. After 1B SFT (Assistant-Filtered)"
else:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) across all 500 answers (mean ± SEM over 100 questions)"
    tag = "Token-Level Midtraining Filtering: Before SFT vs. After 1B SFT (All Answers)"

fig.text(0.048, 0.942, "Token-Level Midtraining Filtering Before & After 1B SFT (OLMo-3 7B, 10B Mid + 1B SFT)", fontsize=14.6, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.048, 0.886, subtitle, fontsize=9.0, color=C_MUTED, ha="left")
fig.text(0.048, 0.748, tag, fontsize=10.4, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_STAGE1, lw=1.6, ls="-", label="Stage 1 (before midtraining)"),
    Patch(facecolor=C_CTRL, edgecolor="#333333", lw=0.7, label="Control 10B (unmasked mid)"),
    Patch(facecolor=C_TOP, edgecolor="#333333", lw=0.7, label="Mid Tok top 10% masked"),
    Patch(facecolor=C_BOT, edgecolor="#333333", lw=0.7, label="Mid Tok bot 10% masked"),
    Line2D([0], [0], color=C_FULL_SFT, lw=1.6, ls=(0, (6, 4)), label="Control 10B + Full SFT"),
]
fig.legend(
    handles=legend_handles, loc="upper left", ncol=5, frameon=False,
    fontsize=8.4, bbox_to_anchor=(0.044, 0.860), handlelength=1.4, columnspacing=1.0,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
