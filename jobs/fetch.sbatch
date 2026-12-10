#!/bin/bash
#SBATCH --job-name=midspeed_fetch
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
# Downloads on a compute node (a login node killed the checkpoint sync). Uses no GPU.
# 1. The OLMo-core checkpoint stage1-step1413814 (model and optimizer, 88 GB), the start
#    of experiment 1. The sync skips files that are already complete.
# 2. The 10% Dolmino pool (about 10B tokens, 40 GB). The fetch skips finished files.
set -euo pipefail

W=$SCRATCHDIR/midspeed
M=$SLURM_SUBMIT_DIR/..  # submit from ~/midspeed/jobs
export HF_HOME=$W/hf PATH=$W/env/bin:$PATH

date; echo "=== checkpoint"
hf buckets sync hf://buckets/allenai/ai2-llm/checkpoints/OLMo25/step1413814 \
  "$W/ckpt/stage1-step1413814" --format quiet
du -sh "$W/ckpt/stage1-step1413814"; find "$W/ckpt/stage1-step1413814" -type f | wc -l

date; echo "=== pool"
python -I "$M/midspeed.py" sample --fraction 0.10 --seed 0 --out "$W/pool"
du -sh "$W/pool"; date
