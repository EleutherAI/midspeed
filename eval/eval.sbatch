#!/bin/bash
#SBATCH --job-name=midspeed_eval
#SBATCH --output=%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=12:00:00
# Generate and judge one behavior with the eval pipeline (evaluation.yaml), on one GPU.
# Submit from ~/midspeed/eval as an array, one task per behavior:
#   sbatch --array=0-2 eval.sbatch
# Add LIMIT=3 to --export for a smoke test. The same command resumes a run that stopped.
# The judges call OpenRouter with the key in ~/.secrets/openrouter. Add NO_GENERATE=1 to judge
# the answers that exist, without a model on the GPU.
# To run only some arms, name them (a model that is not exported yet stops the run):
#   sbatch --array=0-2 --export=ALL,CHECKPOINTS="sft base_okay" eval.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
E=$SLURM_SUBMIT_DIR
BEHAVIORS=(bold_formatting both_sides refuse_redirect)
B=${BEHAVIORS[$SLURM_ARRAY_TASK_ID]}
export W HF_HOME=$W/hf TMPDIR=$W/tmp/$SLURM_JOB_ID PATH=$W/eval-env/bin:$PATH
# vLLM and Triton keep their compile caches in the home folder by default. Tasks that start
# together then read files that another task replaces: "Stale file handle" (jobs 9242037_0,
# 9242042_1). Each task gets its own caches.
export VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
# report.py reads its rules from configs/evaluation.yaml in the pipeline folder, whatever
# config run.py gets, so the config must be at that path.
mkdir -p "$TMPDIR" "$E/pipeline/configs"
envsubst '${W}' < "$E/evaluation.yaml" > "$TMPDIR/evaluation.yaml"
# The array tasks start together. Two mv to the same path can fail there (job 9158336_1),
# so a task leaves a config with the same content alone.
cmp -s "$TMPDIR/evaluation.yaml" "$E/pipeline/configs/evaluation.yaml" ||
  mv "$TMPDIR/evaluation.yaml" "$E/pipeline/configs/evaluation.yaml"
if [ "${NO_JUDGE:-0}" != 1 ]; then
  OPENROUTER_API_KEY=$(cat ~/.secrets/openrouter)
  export OPENROUTER_API_KEY
else
  unset OPENROUTER_API_KEY
fi
cd "$E/pipeline"
date
python src/run.py configs/evaluation.yaml --behavior "$B" ${LIMIT:+--limit "$LIMIT"} \
  ${CHECKPOINTS:+$(printf -- '--checkpoint %s ' $CHECKPOINTS)} ${NO_GENERATE:+--no-generate}
rm -rf "${TMPDIR:?}"
echo "done $(date)"
