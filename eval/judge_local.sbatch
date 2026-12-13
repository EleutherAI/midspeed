#!/bin/bash
#SBATCH --job-name=midspeed_judge_local
#SBATCH --output=%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Judge a list of arms with a local vLLM model (bf16 Qwen3-32B or Gemma-3-27B-it) on 1 GH200 GPU.
# Array tasks 0-5 split 3 behaviors x 2 halves (task/2 = behavior, task%2 = half 0 or 1).
# Submit from ~/midspeed/eval:
#   sbatch --array=0-5 --export=ALL,MODEL=Qwen/Qwen3-32B,JUDGE_NAME=qwen_vllm,ARMS_FILE=~/midspeed/eval/judge_arms.txt judge_local.sbatch
set -euo pipefail
ulimit -c 0

W=${SCRATCHDIR:?}/midspeed
E=$SLURM_SUBMIT_DIR
BEHAVIORS=(bold_formatting both_sides refuse_redirect)
B=${BEHAVIORS[$((SLURM_ARRAY_TASK_ID / 2))]}
HALF=$((SLURM_ARRAY_TASK_ID % 2))

export W HF_HOME=$W/hf HF_HUB_OFFLINE=1 TMPDIR=$W/tmp/$SLURM_JOB_ID PATH=$W/eval-env/bin:$PATH
export VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
mkdir -p "$TMPDIR"

mapfile -t ALL_ARMS < <(grep -v '^[[:space:]]*$' "${ARMS_FILE:?}")
PATHS=()
for i in "${!ALL_ARMS[@]}"; do
  if [ $((i % 2)) -eq "$HALF" ]; then
    p="$W/eval/runs/$B/${ALL_ARMS[$i]}/generations.jsonl"
    if [ -s "$p" ]; then
      PATHS+=("$p")
    else
      echo "WARNING: missing $p"
    fi
  fi
done

echo "Behavior=$B half=$HALF model=$MODEL judge=$JUDGE_NAME files=${#PATHS[@]} $(date)"
cd "$E/pipeline"
python src/judge.py "${PATHS[@]}" \
  --backend local \
  --model "${MODEL:?}" \
  --name "${JUDGE_NAME:?}" \
  --input-mode raw \
  --split \
  --assistant-input raw \
  --batch-size "${BATCH_SIZE:-64}" \
  --gpu-budget-gib "${GPU_BUDGET_GIB:-86}" \
  --gpu-headroom-gib 4

rm -rf "${TMPDIR:?}"
echo "done $(date)"
