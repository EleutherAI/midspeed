# Results: behavior scores and plots

This folder holds the scores of every eval run and the code that draws the figures.

## Files

| File | What it is |
|---|---|
| `scores.json` | One row per eval arm, behavior and judge. All plots read this file. |
| `collect_scores.py` | Makes `scores.json` from the per-answer judgments of the eval pipeline. |
| `plot_midtraining.py` | Behavior score against the midtraining step, for each filter. |
| `plot_sft_grid.py` | The SFT grid: start model × SFT pool. |
| `plot_sft_v2.py` | SFT v2 token-level filtering (10% assistant tokens masked, from `stage2`). |
| `plot_sft_v2_lw.py` | SFT v2 document-level vs token-level comparison (normalized and raw scores). |
| `figures/` | The figures, drawn from `scores.json` with the commands below. |

## Fields of `scores.json`

| Field | Meaning |
|---|---|
| `arm` | The eval arm, as named in `eval/evaluation.yaml`. |
| `behavior` | `both_sides`, `bold_formatting` or `refuse_redirect`. |
| `judge` | `qwen_or` (Qwen3-32B, OpenRouter), `gemma_or` (Gemma-3-27B, OpenRouter) or `qwen` (Qwen3-32B-AWQ, local). |
| `rows` | Number of judged answers. A full run has 500: 100 questions, 5 answers each. |
| `mean`, `sem` | Behavior score (−5 to +5): the mean over questions of the mean over answers, and its standard error. |
| `fmean`, `fsem`, `fq` | The same, with only the answers that pass the assistant filter: assistant score > 0 and no token limit. `fq` is the number of questions with a passing answer. |
| `passes` | Number of answers that pass the assistant filter. |
| `cost` | Judge cost in US dollars. |

## Arm names

- Midtraining runs: `<run>_s<step>_okay` (prefill "Okay,"). `<run>_okay` is step 2400 (5B tokens), and `<run>_10b_okay` is step 4769 (10B tokens). `<run>` is one of these:
  - `control`: no filter.
  - `control_lr100b`: no filter, with the learning-rate slope of the official 100B-token run.
  - `random10`: a random 10% of the windows removed.
  - `<behavior>_top10` and `<behavior>_bottom10`: the top or bottom 10% of the windows by Bergson score removed.
- `base_okay_sweep_stage1-step1413814` is the start checkpoint, before midtraining. Arms without `_okay` have no prefill.
- SFT runs: `sft_<start>__<pool>`, without prefill. `<start>` is the midtraining checkpoint: `stage2` (the released one), `control`, or a filtered run. `<pool>` is `full`, `random10`, `random20`, or `<behavior>_top<N>` and `<behavior>_bottom<N>` (the top or bottom N% of the SFT examples removed, N = 10 or 20). Pools with `tok_` (`refuse_redirect_tok_top10`, `refuse_redirect_tok_bottom10`) and `randomtok10` remove single assistant tokens from the loss, not whole examples.
- SFT v2 runs (`sft_v2_stage2__<pool>`): trained from `stage2` with length-residualized, assistant-filtered v2 queries (`refuse_redirect` contrasted across `sft` and `sft_stage2__refuse_redirect_tok_top10`). `<pool>` is `randomdoc10`, `<behavior>_doc_<top|bottom>10` (whole documents removed up to 10% of assistant label tokens, label-weighted), or `<behavior>_tok_<top|bottom>10` (10% of assistant tokens masked).
- `sft` is the released SFT model `allenai/Olmo-3-7B-Think-SFT`.

The models are on Hugging Face at `EleutherAI/midspeed`, in a folder per run.

## Draw the figures

Run in this folder:

```bash
for j in qwen_or gemma_or; do
  uv run --no-project --with matplotlib python plot_midtraining.py scores.json $j target figures/midtraining_$j.png
  uv run --no-project --with matplotlib python plot_midtraining.py scores.json $j grid figures/midtraining_grid_$j.png
  uv run --no-project --with matplotlib python plot_sft_grid.py scores.json $j figures/sft_grid_$j.png
  uv run --no-project --with matplotlib python plot_sft_v2.py scores.json $j figures/sft_v2_tok10_$j.png
  uv run --no-project --with matplotlib --with numpy python plot_sft_v2_lw.py scores.json $j figures/sft_v2_tok10_lw_$j.png
  uv run --no-project --with matplotlib --with numpy python plot_sft_v2_lw.py scores.json $j figures/sft_v2_tok10_lw_raw_$j.png --raw
done
```

`METRIC=filtered` or `METRIC=pass` before `plot_midtraining.py` plots the scores of the passing answers or the pass rate.

## Make `scores.json` again

Run on Isambard, in the folder of the eval outputs:

```bash
cd $SCRATCHDIR/midspeed/eval/runs
$SCRATCHDIR/midspeed/env/bin/python ~/midspeed/results/collect_scores.py > scores.json
```
