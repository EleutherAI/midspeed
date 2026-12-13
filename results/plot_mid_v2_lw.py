"""Plot Midtraining v2 (10B tokens) EK-FAC window-level filtering in the LessWrong post style
('Data filtering works a lot worse than you would expect'):
  - default: normalized score (0 = Stage 1 before midtraining, 1 = Unfiltered Control 10B) on all answers
  - --raw: raw behavior score (-5 to +5) on all answers
  - --filtered: raw behavior score (-5 to +5) on assistant-passing answers (asst > 0, not length-limited)
  - --filtered --norm: normalized score on assistant-passing answers

Run: plot_mid_v2_lw.py scores.json JUDGE out.png [--raw] [--filtered] [--norm]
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
raw_mode = ("--raw" in flags) or (filtered_mode and "--norm" not in flags)

rows = json.load(open(rows_path))
JUDGES = {
    "qwen_or": "Qwen3-32B (OpenRouter)",
    "gemma_or": "Gemma-3-27B (OpenRouter)",
    "qwen_vllm": "Qwen3-32B (bf16 vLLM)",
    "gemma_vllm": "Gemma-3-27B (bf16 vLLM)",
}

C_RANDOM = "#8b7cf6"
C_TOP = "#f5a631"
C_BOT = "#22b59b"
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

mkey = "fmean" if filtered_mode else "mean"
ekey = "fsem" if filtered_mode else "sem"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
})

fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.2), sharey=True)
fig.subplots_adjust(left=0.065, right=0.955, top=0.68, bottom=0.14, wspace=0.25)

x = np.arange(3)
bar_width = 0.58

all_vals = []
panel_data = []
for bkey, title in BEHAVIORS:
    base_r = by_key[("base_okay_sweep_stage1-step1413814", bkey)]
    ctrl_r = by_key[("control_10b_okay", bkey)]
    b0 = base_r[mkey]
    u1 = ctrl_r[mkey]
    denom = u1 - b0

    spec = [
        ("random10_10b_okay", "Random\n10%", C_RANDOM),
        (f"mid_v2_{bkey}_top10_10b_okay", "EK-FAC\ntop 10%", C_TOP),
        (f"mid_v2_{bkey}_bottom10_10b_okay", "EK-FAC\nbot 10%", C_BOT),
    ]
    items = []
    for arm, lbl, col in spec:
        r = by_key.get((arm, bkey))
        if r is None or r.get(mkey) is None:
            items.append((None, None, col, lbl, None))
            continue
        pass_pct = r["passes"] / r["rows"] * 100.0
        if raw_mode:
            v, e = r[mkey], r[ekey] or 0.0
        else:
            v, e = (r[mkey] - b0) / denom, (r[ekey] or 0.0) / abs(denom)
        items.append((v, e, col, lbl, pass_pct))
        all_vals.extend([v - e, v + e])

    y_unfilt = u1 if raw_mode else 1.0
    y_base = b0 if raw_mode else 0.0
    all_vals.extend([y_unfilt, y_base])
    panel_data.append((bkey, title, b0, u1, y_base, y_unfilt, ctrl_r["passes"] / ctrl_r["rows"] * 100.0, items))

if raw_mode:
    ymin = min(-4.9, min(all_vals) - 0.85)
    ymax = max(5.5, max(all_vals) + 0.95)
else:
    ymin = min(-0.25, min(all_vals) - 0.18)
    ymax = max(1.55, max(all_vals) + 0.28)

halo = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92)

for col_i, (bkey, title, b0, u1, y_base, y_unfilt, ctrl_pass, items) in enumerate(panel_data):
    ax = axes[col_i]
    ax.set_ylim(ymin, ymax)
    span = ymax - ymin

    ax.axhline(y_unfilt, color=C_UNFILT, ls=(0, (6, 4)), lw=1.4, zorder=1)
    ax.axhline(y_base, color=C_BASE, ls="-", lw=1.4, zorder=1)
    if raw_mode:
        ax.axhline(0.0, color="#cbd5e1", ls=":", lw=0.9, zorder=0)

    labels = []
    for xi, (v, e, col, lbl, pass_pct) in enumerate(items):
        labels.append(lbl)
        if v is None:
            # Clean placeholder centered between Stage 1 and Control 10B
            ymid = 0.5 * (y_base + y_unfilt)
            ph_h = max(0.11 * span, min(0.22 * span, abs(y_unfilt - y_base) * 0.55))
            ax.bar(
                xi, ph_h, bottom=ymid - ph_h * 0.5, width=bar_width,
                facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.0,
                linestyle="--", hatch="///", zorder=2,
            )
            ax.text(
                xi, ymid, "running\n(10B)",
                ha="center", va="center", fontsize=7.8, color=C_MUTED,
                fontweight="bold", bbox=halo, zorder=4,
            )
            continue

        ax.bar(xi, v, width=bar_width, color=col, edgecolor="#333333", linewidth=0.75, zorder=2)
        ax.errorbar(
            xi, v, yerr=e, fmt="none", ecolor="#1f2937",
            elinewidth=1.2, capsize=3.0, capthick=1.05, zorder=3,
        )
        val_txt = f"{v:+.2f}" if raw_mode else f"{v:.2f}"
        sub_txt = f"{val_txt}\n({pass_pct:.0f}%)"
        if v >= 0:
            ax.text(
                xi, v + e + 0.02 * span, sub_txt, ha="center", va="bottom",
                fontsize=7.6, color=C_TEXT, linespacing=1.05, zorder=4,
            )
        else:
            ax.text(
                xi, v - e - 0.02 * span, sub_txt, ha="center", va="top",
                fontsize=7.6, color=C_TEXT, linespacing=1.05, zorder=4,
            )

    dy = 0.015 * span
    unfilt_lbl = f"Control\n({u1:+.2f})" if raw_mode else f"Control\n(1.00)"
    base_lbl = f"Stage 1\n({b0:+.2f})" if raw_mode else "Stage 1\n(0.00)"
    # Place line labels in dedicated right margin (x=2.44..3.15) so they never touch bars
    ax.text(3.14, y_unfilt + dy, unfilt_lbl, color=C_UNFILT, fontsize=7.5, fontweight="bold", ha="right", va="bottom", linespacing=1.05, bbox=halo, zorder=5)
    ax.text(3.14, y_base + dy, base_lbl, color=C_BASE, fontsize=7.5, fontweight="bold", ha="right", va="bottom", linespacing=1.05, bbox=halo, zorder=5)

    ax.annotate(
        "",
        xy=(1.035, y_base), xycoords=("axes fraction", "data"),
        xytext=(1.035, y_unfilt), textcoords=("axes fraction", "data"),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#475569", lw=1.1),
        annotation_clip=False,
    )

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, color="#334155")
    ax.set_xlim(-0.55, 3.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(axis="both", length=0, colors="#475569", pad=5)

    if col_i == 0:
        if raw_mode and filtered_mode:
            ylabel = "Behavior score (−5 to +5, assistant > 0)"
        elif raw_mode:
            ylabel = "Behavior score (−5 to +5, all answers)"
        else:
            ylabel = "Normalized score (0 = Stage 1, 1 = Control 10B)"
        ax.set_ylabel(ylabel, fontsize=10.2, color="#334155")

if filtered_mode and raw_mode:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) on assistant-passing answers (asst > 0, no length limit); (%) = assistant pass rate"
    tag = "10B Midtraining — Assistant-Filtered Answers"
elif raw_mode:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) across all 500 answers (mean ± SEM over 100 questions); (%) = assistant pass rate"
    tag = "10B Midtraining — All Answers (Raw)"
else:
    subtitle = f"All rows scored with {JUDGES[judge]}; normalized to Stage 1 start (0) and Unfiltered Control 10B (1) across all answers; (%) = assistant pass rate"
    tag = "10B Midtraining — All Answers (Normalized)"

fig.text(0.065, 0.935, "Window-Level EK-FAC Filtering in Midtraining (OLMo-3 7B, 10B Tokens, v2)", fontsize=15.0, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.065, 0.878, subtitle, fontsize=9.2, color=C_MUTED, ha="left")
fig.text(0.065, 0.765, tag, fontsize=10.8, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_BASE, lw=1.6, ls="-", label="Stage 1 (target)"),
    Patch(facecolor=C_RANDOM, edgecolor="#333333", lw=0.7, label="Random 10%"),
    Patch(facecolor=C_TOP, edgecolor="#333333", lw=0.7, label="EK-FAC top 10% removed"),
    Patch(facecolor=C_BOT, edgecolor="#333333", lw=0.7, label="EK-FAC bot 10% removed"),
    Line2D([0], [0], color=C_UNFILT, lw=1.6, ls=(0, (6, 4)), label="Control 10B (unfiltered)"),
]
fig.legend(
    handles=legend_handles, loc="upper right", ncol=5, frameon=False,
    fontsize=8.4, bbox_to_anchor=(0.96, 0.825), handlelength=1.4, columnspacing=0.95,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
