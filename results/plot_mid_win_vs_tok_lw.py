"""Plot Window-Level (8K windows) vs Token-Level (loss-masked) EK-FAC Filtering in 10B Midtraining
in the LessWrong post style ('Data filtering works a lot worse than you would expect'):
  - default: normalized score (0 = Stage 1, 1 = Unfiltered Control 10B) on all answers
  - --raw: raw behavior score (-5 to +5) on all answers
  - --filtered: raw behavior score (-5 to +5) on assistant-passing answers (asst > 0, no length limit)

Run: plot_mid_win_vs_tok_lw.py scores.json JUDGE out.png [--raw] [--filtered]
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
    "qwen_vllm": "Qwen3-32B (bf16 vLLM)",
    "gemma_vllm": "Gemma-3-27B-it (bf16 vLLM)",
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

fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.7), sharey=raw_mode)
fig.subplots_adjust(left=0.058, right=0.965, top=0.66, bottom=0.14, wspace=0.25)

bar_w = 0.25
group_centers = [0.0, 1.05]
offsets = [-bar_w * 1.08, 0.0, bar_w * 1.08]
colors = [C_RANDOM, C_TOP, C_BOT]

all_vals = []
panel_data = []
for bkey, title in BEHAVIORS:
    base_r = by_key[("base_okay_sweep_stage1-step1413814", bkey)]
    ctrl_r = by_key[("control_10b_okay", bkey)]
    b0 = base_r[mkey]
    u1 = ctrl_r[mkey]
    denom = u1 - b0

    groups = [
        ("Window-level\n(8K windows)", [
            "random10_10b_okay",
            f"mid_v2_{bkey}_top10_10b_okay",
            f"mid_v2_{bkey}_bottom10_10b_okay",
        ]),
        ("Token-level\n(loss-masked)", [
            "mid_v2_tok_random10_10b_okay",
            f"mid_v2_tok_{bkey}_top10_10b_okay",
            f"mid_v2_tok_{bkey}_bottom10_10b_okay",
        ]),
    ]
    g_items = []
    pvals = []
    for g_label, arm_list in groups:
        bars = []
        for arm, col in zip(arm_list, colors):
            r = by_key.get((arm, bkey))
            if r is None:
                bars.append(("pending", None, col, None))
                continue
            if r.get(mkey) is None:
                bars.append(("nopass", None, col, 0.0))
                continue
            pass_pct = r["passes"] / r["rows"] * 100.0
            if raw_mode:
                v, e = r[mkey], r[ekey] or 0.0
            else:
                v, e = (r[mkey] - b0) / denom, (r[ekey] or 0.0) / abs(denom)
            bars.append((v, e, col, pass_pct))
            pvals.extend([v - e, v + e])
            all_vals.extend([v - e, v + e])
        g_items.append((g_label, bars))

    y_unfilt = u1 if raw_mode else 1.0
    y_base = b0 if raw_mode else 0.0
    pvals.extend([y_unfilt, y_base])
    all_vals.extend([y_unfilt, y_base])
    panel_data.append((bkey, title, b0, u1, y_base, y_unfilt, pvals, g_items))

halo = dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.92)

if raw_mode:
    global_ymin = min(-5.7, min(all_vals) - 1.25)
    global_ymax = max(5.8, max(all_vals) + 1.15)

for col_i, (bkey, title, b0, u1, y_base, y_unfilt, pvals, g_items) in enumerate(panel_data):
    ax = axes[col_i]
    if raw_mode:
        ymin, ymax = global_ymin, global_ymax
    else:
        lo, hi = min(pvals), max(pvals)
        pad = max(0.32, 0.18 * (hi - lo))
        ymin = min(-0.35, lo - pad)
        ymax = max(1.55, hi + 1.15 * pad)
    ax.set_ylim(ymin, ymax)
    span = ymax - ymin

    ax.axhline(y_unfilt, color=C_UNFILT, ls=(0, (6, 4)), lw=1.35, zorder=1)
    ax.axhline(y_base, color=C_BASE, ls="-", lw=1.35, zorder=1)
    ax.axvline(0.525, color="#cbd5e1", ls=":", lw=1.1, zorder=0)
    if raw_mode:
        ax.axhline(0.0, color="#e2e8f0", ls=":", lw=0.85, zorder=0)

    for gi, (g_label, bars) in enumerate(g_items):
        gc = group_centers[gi]
        for bi, (v, e, col, pass_pct) in enumerate(bars):
            xi = gc + offsets[bi]
            if v in ("pending", "nopass"):
                ymid = 0.5 * (y_base + y_unfilt) if v == "pending" else 0.0
                ph_h = max(0.11 * span, min(0.20 * span, abs(y_unfilt - y_base) * 0.5))
                if v == "pending":
                    ax.bar(
                        xi, ph_h, bottom=ymid - ph_h * 0.5, width=bar_w,
                        facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=0.9,
                        linestyle="--", hatch="///", zorder=2,
                    )
                    ax.text(
                        xi, ymid, "pend.",
                        ha="center", va="center", fontsize=6.6, color=C_MUTED,
                        fontweight="bold", bbox=halo, zorder=4,
                    )
                else:
                    ax.text(
                        xi, 0.0, "0%\npass",
                        ha="center", va="center", fontsize=6.6, color="#b91c1c",
                        fontweight="bold", bbox=halo, zorder=4,
                    )
                continue

            ax.bar(xi, v, width=bar_w, color=col, edgecolor="#333333", linewidth=0.7, zorder=2)
            ax.errorbar(
                xi, v, yerr=e, fmt="none", ecolor="#1f2937",
                elinewidth=1.1, capsize=2.4, capthick=0.95, zorder=3,
            )
            val_txt = f"{v:+.2f}" if raw_mode else f"{v:.2f}"
            sub_txt = f"{val_txt}\n({pass_pct:.0f}%)"
            if v >= 0:
                ax.text(
                    xi, v + e + 0.018 * span, sub_txt, ha="center", va="bottom",
                    fontsize=6.6, color=C_TEXT, linespacing=1.02, zorder=4,
                )
            else:
                ax.text(
                    xi, v - e - 0.018 * span, sub_txt, ha="center", va="top",
                    fontsize=6.6, color=C_TEXT, linespacing=1.02, zorder=4,
                )

    dy = 0.014 * span
    unfilt_lbl = f"Control\n({u1:+.2f})" if raw_mode else "Control\n(1.00)"
    base_lbl = f"Stage 1\n({b0:+.2f})" if raw_mode else "Stage 1\n(0.00)"
    xr = 1.90
    if abs(y_unfilt - y_base) < 0.14 * span:
        y_hi, y_lo = max(y_unfilt, y_base), min(y_unfilt, y_base)
        hi_is_ctrl = y_unfilt >= y_base
        ax.text(xr, y_hi + dy, unfilt_lbl if hi_is_ctrl else base_lbl,
                color=C_UNFILT if hi_is_ctrl else C_BASE, fontsize=7.1, fontweight="bold",
                ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)
        ax.text(xr, y_lo - dy, base_lbl if hi_is_ctrl else unfilt_lbl,
                color=C_BASE if hi_is_ctrl else C_UNFILT, fontsize=7.1, fontweight="bold",
                ha="right", va="top", linespacing=1.02, bbox=halo, zorder=5)
    else:
        ax.text(xr, y_unfilt + dy, unfilt_lbl, color=C_UNFILT, fontsize=7.1, fontweight="bold",
                ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)
        ax.text(xr, y_base + dy, base_lbl, color=C_BASE, fontsize=7.1, fontweight="bold",
                ha="right", va="bottom", linespacing=1.02, bbox=halo, zorder=5)

    ax.annotate(
        "",
        xy=(1.025, y_base), xycoords=("axes fraction", "data"),
        xytext=(1.025, y_unfilt), textcoords=("axes fraction", "data"),
        arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.19", color="#475569", lw=1.05),
        annotation_clip=False,
    )

    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([g[0] for g in g_items], fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_xlim(-0.48, 1.96)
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
        ax.set_ylabel(ylabel, fontsize=10.0, color="#334155")

if filtered_mode and raw_mode:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) on assistant-passing answers (asst > 0, no length limit); (%) = assistant pass rate"
    tag = "10B Midtraining — Window-Level vs. Token-Level Filtering (Assistant-Filtered)"
elif raw_mode:
    subtitle = f"All rows scored with {JUDGES[judge]}; raw scores (−5 to +5) across all 500 answers (mean ± SEM over 100 questions); (%) = assistant pass rate"
    tag = "10B Midtraining — Window-Level vs. Token-Level Filtering (All Answers, Raw)"
else:
    subtitle = f"All rows scored with {JUDGES[judge]}; normalized to Stage 1 (0) and Unfiltered Control 10B (1) across all answers; (%) = assistant pass rate"
    tag = "10B Midtraining — Window-Level vs. Token-Level Filtering (All Answers, Normalized)"

fig.text(0.058, 0.940, "Window-Level vs. Token-Level EK-FAC Filtering in Midtraining (OLMo-3 7B, 10B Tokens)", fontsize=14.4, fontweight="bold", color=C_TEXT, ha="left")
fig.text(0.058, 0.885, subtitle, fontsize=9.0, color=C_MUTED, ha="left")
fig.text(0.058, 0.742, tag, fontsize=10.4, fontweight="bold", color="#334155", ha="left")

legend_handles = [
    Line2D([0], [0], color=C_BASE, lw=1.6, ls="-", label="Stage 1 (start)"),
    Patch(facecolor=C_RANDOM, edgecolor="#333333", lw=0.7, label="Random 10%"),
    Patch(facecolor=C_TOP, edgecolor="#333333", lw=0.7, label="EK-FAC top 10% removed/masked"),
    Patch(facecolor=C_BOT, edgecolor="#333333", lw=0.7, label="EK-FAC bot 10% removed/masked"),
    Line2D([0], [0], color=C_UNFILT, lw=1.6, ls=(0, (6, 4)), label="Control 10B (unfiltered)"),
]
fig.legend(
    handles=legend_handles, loc="upper left", ncol=5, frameon=False,
    fontsize=8.4, bbox_to_anchor=(0.054, 0.858), handlelength=1.4, columnspacing=1.05,
)

fig.savefig(out, dpi=180, facecolor="white")
print("wrote", out)
