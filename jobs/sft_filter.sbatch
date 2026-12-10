#!/bin/bash
#SBATCH --job-name=midspeed_sft_filter
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=01:00:00
# Write the filtered SFT pools: the top PCT% and the bottom PCT% of the examples removed, by
# the Bergson score of each behavior in BEHAVIORS, and a random PCT% removed. PCT is 10 by
# default. A pool that exists is skipped. Uses no GPU. Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,BEHAVIORS="both_sides bold_formatting",PCT=20 sft_filter.sbatch
# SCORES is the score folder ($W/sft/scores by default). UNIT=token takes assistant tokens out
# of the loss instead (midspeed.py sft-mask), with per-token scores, and writes the pools
# randomtok<PCT>_seed0 and <behavior>_tok_bergson_<top|bottom><PCT>.
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
M=$SLURM_SUBMIT_DIR/..
export PATH=$W/env/bin:$PATH
P=${POOL_OUT:-$W/sft/pools}
PCT=${PCT:-10}
F=$(printf "0.%02d" "$PCT")
SCORES=${SCORES:-$W/sft/scores}
EXTRA=()
case ${UNIT:-example} in
  example)
    CMD=sft-filter; RAND=random; TAG=bergson
    if [ "${WEIGHT_BY_LABELS:-0}" = 1 ]; then EXTRA+=(--weight-by-labels); fi
    if [ -n "${BUDGET:-}" ]; then EXTRA+=(--budget "$BUDGET"); fi
    ;;
  token) CMD=sft-mask; RAND=randomtok; TAG=tok_bergson ;;
  *) echo "UNIT must be example or token" >&2; exit 1 ;;
esac
mkdir -p "$P"
[ -d "$P/${RAND}${PCT}_seed0" ] || python -I "$M/midspeed.py" $CMD --pool "$W/sft/pool" --remove random \
  --seed 0 --fraction "$F" ${EXTRA[@]+"${EXTRA[@]}"} --out "$P/${RAND}${PCT}_seed0"
for B in ${BEHAVIORS:-}; do
  for R in top bottom; do
    [ -d "$P/${B}_${TAG}_${R}${PCT}" ] || python -I "$M/midspeed.py" $CMD --pool "$W/sft/pool" \
      --scores "$SCORES/$B" --behavior "$B" --remove "$R" --fraction "$F" ${EXTRA[@]+"${EXTRA[@]}"} --out "$P/${B}_${TAG}_${R}${PCT}"
  done
done
du -sh "$P"/*
