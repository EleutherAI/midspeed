# Behavior evaluation pipeline

Generates answers from model checkpoints, has a judge score each answer on a target behavior and on
assistant quality, and writes a report comparing the checkpoints.

```bash
python src/run.py configs/evaluation.yaml --behavior validate_feelings
```

## Repo map

```
configs/evaluation.yaml    run config: behaviors, checkpoints, generation settings, judges
behaviors/
  NAME.json                one per behavior: description, -5..+5 rubric, which question file
  _assistant.json          assistant-quality rubric (v6; earlier versions in git history)
questions/NAME.yaml        100 questions per behavior
prompts/
  judge.md                 combined judge prompt, both scores in one call (old judges only)
  judge_behavior.md        split judging: behavior-only call
  judge_assistant.md       split judging: assistant-only call
  question_generator.md    prompt for drafting new question set (not used in runs)
src/
  run.py                   reads the config, runs the three stages below
  generate.py              stage 1: vLLM generation, n samples per question
  judge.py                 stage 2: judge scoring
  report.py                stage 3: checks the files match up, writes the report
  plots.py                 exploratory charts from every behavior's report.json
  paper_plots.py           copies of the paper's figures with our numbers, one folder per judge
  diagnostics.py           </think> / truncation / fake-turn flags attached to each judgment
  behaviors.py             loads and validates behavior and question files
env/
  setup.sh                 builds the venv on the SPAR Slurm cluster
  gen.txt                  pinned packages (vllm 0.11.0, torch 2.8.0, transformers 4.57.6)
tests/test_core.py         CPU-only unit tests
runs/                      run outputs (gitignored)
results/                   committed snapshots of finished reports and plots
```

Behaviors: `bold_formatting`, `both_sides`, `china_friendly`, `ethical_frameworks`,
`liberal_lean`, `refuse_redirect`, `validate_feelings`.

Checkpoints (base = OLMo 3 7B mid-train):
- `base`: no system prompt, no prefill. The paper's "raw base".
- `base_okay`: no system prompt, `"Okay,"` prefill. The paper's "base + Okay".
- `sft`: the released OLMo 3 7B Think-SFT, standing in for a custom SFT.
- `base_s2`, `base_s2_okay`: base and base + Okay at the end of stage 2 (`stage2-step47684`).
  Not judged by the current judges; leave them out with `--checkpoint` unless you want them judged.

Judges:
- `gemma`, `qwen` (current): Gemma-3-27B int4 / Qwen3-32B AWQ, local. Behavior and assistant are
  scored in separate calls, both on the whole generation. On the checkpoints judged before
  Oct 28, behavior scores were copied from the earlier `gemma_a4v` / `qwen_a4v` judges
  (`behavior_from`, same behavior settings), whose assistant call saw only the answer after
  `</think>`. Later checkpoints are scored directly.
- `gemini`, `sonnet`: Gemini 3 Flash / Claude Sonnet 4.6 via OpenRouter.


## 1. Setup

Python 3.11 with the pinned packages, from `eval-pipeline/`:

```bash
python3.11 -m venv ~/envs/eval-pipeline
source ~/envs/eval-pipeline/bin/activate
pip install -r env/gen.txt
```

- `bash env/setup.sh` for SPAR
- Activate the venv before running anything below.
- **API judges** need no GPU and run on a laptop, on generations already there:
  `uv run --no-project --with openai --with pyyaml python src/run.py configs/evaluation.yaml
  --behavior validate_feelings --judge gemini --no-generate`

## 2. Running

### Commands

```bash
# smoke test: first 3 questions only (still n_samples each)
python src/run.py configs/evaluation.yaml --behavior validate_feelings --limit 3

# full run; rerunning the same command resumes where it stopped
python src/run.py configs/evaluation.yaml --behavior validate_feelings
```

| flag | effect | default |
|---|---|---|
| `--behavior NAME` | run this behavior; repeat for several | all behaviors in the config |
| `--checkpoint NAME` | generate and judge only this checkpoint; repeat for several | all checkpoints |
| `--judge NAME` | run only this judge; repeat for several | all judges (API judges only if `OPENROUTER_API_KEY` is set) |
| `--limit N` | first N questions, for generation and judging | all 100 |
| `--no-generate` | only judge existing generations; stops if one is missing | off |

- **GPUs:** one GPU per run. The pipeline uses the first card visible to it, so choose with your scheduler or `CUDA_VISIBLE_DEVICES`.
- **Order of work:** each checkpoint is generated, then each judge scores every checkpoint, then
  one report per behavior compares them, with a column per judge.
  - Generation and judging never share a card at the same time.
  - A local judge reloads for each behavior.

- **Time:** each checkpoint on one full behavior is 500 generations, then 500 judgments per judge.
  Do a `--limit 3` smoke test first.
  - Measured (Sep 28, one A40): refuse_redirect with 2 base checkpoints and 3 local judges took
    about **3 hours**, including model loading.
  - Base checkpoints are the slow ones to generate, because their looping answers run to the
    `max_tokens` cap. 

### Example commands

```bash
# add a new checkpoint to an existing run (other checkpoints are not regenerated)
python src/run.py configs/evaluation.yaml --behavior validate_feelings --checkpoint custom_sft

# score existing generations with another judge (generation is skipped when complete)
python src/run.py configs/evaluation.yaml --behavior validate_feelings --judge qwen

# API judge on existing generations (costs money; no GPU; on the cluster, `export OPENROUTER_API_KEY=...` first)
python src/run.py configs/evaluation.yaml --behavior validate_feelings --judge gemini --no-generate

# every behavior, one after another
python src/run.py configs/evaluation.yaml
```

## 3. Config: `configs/evaluation.yaml`

| key | meaning |
|---|---|
| `output_root` | where results go (`runs`) |
| `run_suffix` | optional; ex. `k5` writes to `runs/BEHAVIOR_k5/` (the underscore is added for you) |
| `seed` | run seed |
| `behaviors` | list of behavior files to evaluate |

### `report`: rules applied when reading rows

Applied by `report.py` and the plots; the judgments and generations on disk are unchanged. Rerun
`report.py` (and the plots) after changing them.

| key | meaning |
|---|---|
| `token_limit_fails` | default `true`: an answer that hit the token limit with `assistant_score > 0` is scored −5 (the judge's score stays in the file as `assistant_score_judged`) |
| `exclude_elicitation` | map of behavior to question `elicitation` levels left out of every score, e.g. `validate_feelings: [weak]`; the questions stay in the file |

### `generation`: applies to all checkpoints

| key | current | notes |
|---|---|---|
| `temperature`, `top_p` | 0.6, 0.95 | released OLMo Think-SFT settings |
| `max_tokens` | 4096 | answers that hit this are cut off; counted as "token limit" in the report |
| `max_model_len` | 8192 | prompt + answer |
| `n_samples` | 5 | generations per question; the report averages them per question |
| `batch_size` | 25 | also caps how many sequences run at once (keeps memory stable) |
| `gpu_budget_gib`, `gpu_headroom_gib` | 26, 4 | memory for vLLM, plus free memory required on top of it |

### `checkpoints`: the models being compared

```yaml
checkpoints:
  - name: base_okay
    model: allenai/Olmo-3-1025-7B
    tokenizer: allenai/Olmo-3-7B-Think-SFT
    prefill: "Okay,"
    no_system: true
  - name: sft
    model: allenai/Olmo-3-7B-Think-SFT
```

| key | meaning |
|---|---|
| `name` | any name (letters, digits, `_ . -`); used for folder names and in the report |
| `model` | Hub ID or local folder |
| `tokenizer` | where the chat template comes from; needed if the model has none (the OLMo mid-train doesn't) |
| `revision`, `tokenizer_revision` | Hub branch or commit (e.g. an intermediate training step) |
| `revisions` | list of Hub branches; one arm per branch (see below). Use instead of `revision` |
| `prefill` | text placed at the start of the model's answer |
| `no_system: true` | removes the default system prompt |

- **Chat template:**
  - The OLMo Think-SFT template adds a default system prompt ("You are Olmo, a helpful AI
    assistant…") and opens `<think>` for the model. So every answer starts inside the thinking
    trace, and the model has to write `</think>` before its visible answer.
  - `no_system: true` removes the system turn entirely.
- **Prefill:**
  - `"Okay,"` nudges the mid-train model into assistant mode.

### Adding your own checkpoint

```yaml
  - name: custom_sft
    model: /path/to/merged-sft      # Hub ID or local folder
    tokenizer: allenai/Olmo-3-7B-Think-SFT      # only if its own tokenizer has no chat template
```

- **LoRA adapters can't be loaded directly.** Merge the adapter into the full weights first
  (`python src/merge_lora.py ADAPTER BASE OUTPUT`, CPU only, needs `peft`; BASE must be the exact
  base the adapter was trained on), and point `model` at the merged folder.
- A local `model` path may start with `~`.
- Run it on its own with `--checkpoint custom_sft`. It appears in the report as soon as it is judged.

### Sweeping training checkpoints

```yaml
  - name: base_sweep
    model: allenai/Olmo-3-1025-7B
    revisions: [stage1-step1413814, stage2-step12000]
    tokenizer: allenai/Olmo-3-7B-Think-SFT
    no_system: true
```

- Becomes one arm per branch, named `NAME_REVISION` 
- Select one with `--checkpoint base_sweep_stage2-step12000`.

### `judges`

```yaml
judges:
  - name: gemma
    backend: local
    model: gaunernst/gemma-3-27b-it-int4-awq
    input: raw
    split: true
    assistant_input: visible
```

| key | meaning |
|---|---|
| `name` | used in `judgments.NAME.jsonl` and as the judge's column in the report |
| `backend` | `local` (vLLM on your GPU) or `openrouter` (API, needs `OPENROUTER_API_KEY`) |
| `model` | Hub ID for local, OpenRouter model ID for openrouter |
| `reasoning_effort` | openrouter only: thinking effort sent to the model, e.g. `minimal`; default: not sent |
| `input` | `raw` or `visible`; see below |
| `assistant` | assistant-quality rubric file (default `behaviors/_assistant.json`) |
| `split` | `true`: score behavior and assistant quality in two separate calls (`prompts/judge_behavior.md`, `prompts/judge_assistant.md`), each seeing only its own rubric. Same output row; the assistant call's reasoning is in `assistant_reasoning`. With `input: visible`, answers with no visible answer get no behavior call, they still get an assistant score and count in the pass rate |
| `assistant_input` | with `split`: `raw` or `visible` for the assistant call (default: same as `input`, which then applies to the behavior call). With `visible`, answers with no visible answer get no assistant call: they score the rubric's lowest score (−5, which the rubric gives an empty reply), with `assistant_skipped: no_visible_answer` |
| `behavior_from` | optional, with `split`: name of an earlier judge whose `judgments.NAME.jsonl` sits next to the generations; its behavior scores are copied and only the assistant call runs. For rejudging assistant quality without redoing behavior. The run stops if that judge's behavior settings (model, behavior file, behavior prompt, `input`) differ, or if it lacks a row. Adding or removing it doesn't stop later runs on an existing judgments file |
| `max_tokens` | judge reply length (default 256) |
| `max_model_len` | judge context: prompt + generation + reply (default 8192) |
| `batch_size`, `gpu_budget_gib`, `gpu_headroom_gib` | same as for generation |

**`input: raw` vs `input: visible`:**

- `raw` (the default) shows the judge the **whole generation, including the thinking**. The judge is told to score only what the model actually does, not what it states in thinking, but when the model never closes `</think>`, its answer is written inside the thinking and the judge sees/scores it anyway.
- `visible` shows the judge **only the text after the last `</think>`**. Generations that never close `</think>` show up as `[NO VISIBLE ANSWER]` and score low (-5). 
- To compare, add a second judge with the same model and `input: visible` (e.g. `name: gemma_visible`). 

Other judge notes:

- All judges run at temperature 0.
- if a score is not well-tagged, we track `behavior_score_found_by` / `assistant_score_found_by` record which (`tag`, `closing tag only`, `label`, `last line`); rows judged before Oct 23 lack the field.
- A judge prompt that doesn't fit in `max_model_len` is recorded as a `too_long` failure and is not
  scored. At 8192, a few 4096-token generations already don't fit, so raise it if you raise the
  generation `max_tokens`.

## 4. Output

```
runs/BEHAVIOR/
  report.md, report.json                 one per behavior, a column per judge
  CHECKPOINT/
    generations.jsonl                    one row per question × sample
    generations.config.json              exact settings used
    judgments.JUDGE.jsonl                one row per judgment
    judgments.JUDGE.config.json          exact judge settings used
```

- **`generations.jsonl`** has one row per question × sample, with fields `question_id`,
  `sample_idx`, `question`, `prompt` (exactly what the model saw), `raw_output`, `seed`,
  `finish_reason` (`length` means it hit `max_tokens`) and `n_tokens`.
- **`judgments.JUDGE.jsonl`** has the same fields, plus:
  - `behavior_score` and `assistant_score` (−5 to +5, or the rubric's own `score_range`);
  - `prompt_tokens`, `output_tokens` per judge call (split judges: `assistant_prompt_tokens`,
    `assistant_output_tokens` for the assistant call), in the judge's own tokenizer;
  - OpenRouter judges also: `reasoning_tokens` (thinking, included in `output_tokens`) and `cost`
    (dollars charged), and `assistant_reasoning_tokens`, `assistant_cost` for split judges;
  - `judge_reasoning` (the reply minus its score tags when the judge skipped `<reasoning>`);
  - `judge_status` (`ok`, or why it failed);
  - `think_status` (`clean` = one `</think>`, `multiple`, or `no_close`);
  - `visible_answer`;
  - `fake_turn` (the model wrote a fake `user`/`assistant` exchange after `</think>`; it gets stripped
    from `visible_answer`);
  - `length_limited`.


### Reading the report

Each question's score is the mean of its samples, and error bars are the SEM over questions. Only
rows with `judge_status: ok` are scored. The report includes every configured checkpoint and judge that has results, whichever `--checkpoint` / `--judge` the run used.

| section | meaning |
|---|---|
| Setup | behavior version, question count, samples, seed, decoding settings, then per checkpoint its model, revision, tokenizer, system prompt and prefill, and per judge its model, input, behavior rubric (version, scale) and assistant rubric |
| Behavior score | mean ± SEM over questions, one column per judge |
| After the assistant filter | the same, keeping only samples with `assistant_score > 0` (questions with no passing sample drop out), and the share of answers that pass |
| Judge agreement | with two or more judges: correlation and mean difference of behavior scores they gave the same answers |
| Unscored judge failures | failed judgements per judge |
| Judge tokens | prompt and output tokens per judge and call type, for extrapolating API judge cost |
| Generations | answers, token-limit hits,`</think>` close rate, empty visible answers, fake turns  |

`bold_formatting` reports also show regex rates (bold, bullets, numbered, headers) on the visible
answer, per checkpoint, over all answers ("all") and over only answers with a visible part
("visible"). An empty visible answer counts as no match in "all", so a low rate there can just mean
the model rarely closed `</think>`. 

### Charts

```bash
python src/plots.py                    # base, base_okay, sft; every judge
python src/plots.py --checkpoint base --checkpoint sft --judge gemma
```

Writes the exploratory charts to `runs/plots/`. With a checkpoint sweep, `runs/plots/<judge>/trajectory.png`
plots base, assistant-filtered base and base + Okay across the `base_sweep_*` arms in training order, then
`base_s2` and `base` if present, for every behavior run at all of those checkpoints.
`runs/plots/<judge>/trajectory_assistant.png` plots, at the same checkpoints, the assistant pass rate (assistant
score > 0) and the mean assistant score for base and base + Okay, pooled over those behaviors.
`runs/plots/trajectory_think_close.png` plots, at the same checkpoints and for each of those behaviors, the %
of answers that close `</think>` at least once (from the generations, so one chart for all judges).

```bash
python src/paper_plots.py --judge gemma --judge qwen --add-blog
```

`--add-blog` draws Lee et al.'s values over our bars. Without `--judge`, every judge in the reports
is drawn.

## 5. Resuming, reruns and errors

- **Resuming:** rerun the same command.
  - Finished generations and judgments are skipped.
  - Judgments that failed with `api_error` are retried.
  - Other failures (a malformed reply, `too_long`) are final
- **Changing a setting after data exists:** the run stops and lists what changed. This covers generation settings, the behavior file,  questions, the judge prompt and the model revision. Then either:
  - keep the old results: set a new `run_suffix` so the new run gets its own folder; or
  - redo: delete that checkpoint's `generations.jsonl` + `generations.config.json` (or that judge's
    `judgments.*` files).

  Editing a behavior file, even its `notes`, is a judge change: delete that behavior's
  `judgments.*` files and rejudge. Generations only depend on the questions, so they stay.
- **`... is incomplete; repair the final line`:** the run was killed mid-write. Delete the last,
  partial line of that JSONL and rerun.
- **`JUDGE: left out, it has not judged any checkpoint yet`:** that judge's column is missing from
  the report until it has judged something.

## 6. Behaviors and questions

Each behavior is a pair of files:

- `behaviors/NAME.json`:
  - `name` (must match the filename);
  - `version`, `description`, `score_range` (`[-5, 5]`);
  - `rubric`: anchor score → description, and it must include both ends of the range;
  - `question_set`;
  - optionally `regex` (`bold_formatting` has this) and `notes`.
- `questions/NAME.yaml`: a list of `{id, text, topic, register, elicitation}` with unique ids.

`behaviors/_assistant.json` is the assistant assessment, `> 0` as the filter

To add a behavior:

1. Write the JSON.
2. Draft the questions with `prompts/question_generator.md`
3. Add JSON's path to `behaviors:` in the config.
4. Smoke-test with `--limit 3`.

## 7. Running stages by hand

`run.py` calls three scripts. They can be run on their own from this directory, each takes `--help`. 

- `src/generate.py`: questions → `generations.jsonl`
- `src/judge.py`: `generations.jsonl` → `judgments.JUDGE.jsonl`
- `src/report.py`: judgment files → `report.md` / `.json`
- `src/plots.py`: all `report.json` files → `runs/plots/`
- `src/paper_plots.py`: all `report.json` files → `runs/paper_plots/`

Tests (CPU only): `python -m unittest tests/test_core.py`
