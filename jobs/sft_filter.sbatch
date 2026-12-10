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
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
M=$SLURM_SUBMIT_DIR/..
export PATH=$W/env/bin:$PATH
P=$W/sft/pools
PCT=${PCT:-10}
F=$(printf "0.%02d" "$PCT")
[ -d "$P/random${PCT}_seed0" ] || python -I "$M/midspeed.py" sft-filter --pool "$W/sft/pool" --remove random \
  --seed 0 --fraction "$F" --out "$P/random${PCT}_seed0"
for B in ${BEHAVIORS:-}; do
  for R in top bottom; do
    [ -d "$P/${B}_bergson_${R}${PCT}" ] || python -I "$M/midspeed.py" sft-filter --pool "$W/sft/pool" \
      --scores "$W/sft/scores/$B" --behavior "$B" --remove "$R" --fraction "$F" --out "$P/${B}_bergson_${R}${PCT}"
  done
done
du -sh "$P"/*
