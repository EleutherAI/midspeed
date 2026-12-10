#!/bin/bash
#SBATCH --job-name=midspeed_train_bench
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=01:00:00
# Training speed of the official OLMo-3 7B midtraining recipe on one node (4 GH200),
# 12 steps of 2^21 tokens. Attention backend: flash_2 if FlashAttention imports, else flex.
set -euo pipefail

W=$SCRATCHDIR/midspeed
B=$SLURM_SUBMIT_DIR  # submit from the bench folder; sbatch runs a copy of this script
export PATH=$W/env/bin:$PATH HF_HOME=$W/hf
export MIDSPEED_STEPS=12
if python -I -c "import flash_attn" 2>/dev/null; then export MIDSPEED_ATTN=flash_2; else export MIDSPEED_ATTN=flex; fi
echo "attention backend: $MIDSPEED_ATTN"

OUT=$W/bench/train_$SLURM_JOB_ID
mkdir -p "$OUT"
torchrun --nproc-per-node=4 "$B/train_bench.py" \
  --name "bench_$MIDSPEED_ATTN" --save-folder "$OUT" --data-root "$W/data/dolmino"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
