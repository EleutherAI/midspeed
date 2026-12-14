#!/bin/bash
#SBATCH --job-name=midspeed_mid_mask
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Build token-level boolean label_mask trees for midtraining (top 10% and bottom 10% for BEHAVIOR,
# or random 10% when BEHAVIOR is unset). Uses no GPU, < 2 GB RAM, ~10 GB disk per arm.
# Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,BEHAVIOR=bold_formatting mid_mask.sbatch
#   sbatch --export=ALL,SEED=0 mid_mask.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
M=$SLURM_SUBMIT_DIR/..
export PATH=$W/env/bin:$PATH
SCORE_ROOT=${SCORE_ROOT:-$W/scores_v2_tok}
MASK_OUT=${MASK_OUT:-$W/masks_v2_tok}
FRACTION=${FRACTION:-0.10}
mkdir -p "$MASK_OUT"

if [ -z "${BEHAVIOR:-}" ]; then
  date
  python -I "$M/midspeed.py" mid-mask --pool "$W/pool" --remove random --seed "${SEED:-0}" \
    --fraction "$FRACTION" --out "$MASK_OUT/randomtok10_seed${SEED:-0}"
  du -sh "$MASK_OUT/randomtok10_seed${SEED:-0}"
  date
  exit 0
fi

date
pids=()
for R in top bottom; do
  python -I "$M/midspeed.py" mid-mask --pool "$W/pool" --scores "$SCORE_ROOT/$BEHAVIOR" \
    --behavior "$BEHAVIOR" --remove "$R" --fraction "$FRACTION" \
    --out "$MASK_OUT/${BEHAVIOR}_tok_${R}10" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
du -sh "$MASK_OUT/${BEHAVIOR}_tok_"*
date
