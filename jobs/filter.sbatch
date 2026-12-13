#!/bin/bash
#SBATCH --job-name=midspeed_filter
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Write the pools with the top 10% and the bottom 10% of the windows removed, by the Bergson
# score of BEHAVIOR. Uses no GPU. Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,BEHAVIOR=both_sides filter.sbatch
set -euo pipefail

W=$SCRATCHDIR/midspeed
M=$SLURM_SUBMIT_DIR/..
export PATH=$W/env/bin:$PATH
SCORE_ROOT=${SCORE_ROOT:-$W/scores}
POOL_OUT=${POOL_OUT:-$W/pools}
mkdir -p "$POOL_OUT"
# Without BEHAVIOR: the random control, a pool with a random 10% of the windows removed.
#   sbatch --export=ALL,SEED=0 filter.sbatch
if [ -z "${BEHAVIOR:-}" ]; then
  python -I "$M/midspeed.py" filter --pool "$W/pool" --remove random --seed "${SEED:-0}" --fraction 0.10 \
    --out "$POOL_OUT/random10_seed${SEED:-0}"
  du -sh "$POOL_OUT"/*
  exit 0
fi
# The two pools are independent, so the job writes them at the same time.
pids=()
for R in top bottom; do
  python -I "$M/midspeed.py" filter --pool "$W/pool" --scores "$SCORE_ROOT/$BEHAVIOR" --behavior "$BEHAVIOR" \
    --remove "$R" --fraction 0.10 --out "$POOL_OUT/${BEHAVIOR}_bergson_${R}10" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
du -sh "$POOL_OUT"/*
