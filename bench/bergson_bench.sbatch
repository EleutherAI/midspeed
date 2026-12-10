#!/bin/bash
#SBATCH --job-name=midspeed_bergson_bench
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=01:30:00
# Forward-pass speed, then a Bergson benchmark: CONFIG (default bergson_bench.yaml).
# Each step prints its wall time. The job stops at the first failure.
set -euo pipefail

W=$SCRATCHDIR/midspeed
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH
B=$SLURM_SUBMIT_DIR  # submit from the bench folder; sbatch runs a copy of this script
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9137610).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
cd "$W/logs"

step() { echo "=== $1 start $(date -Is)"; local t=$SECONDS; "${@:2}"; echo "=== $1 done in $((SECONDS - t)) s"; }

[ -d "$W/bench/data/windows" ] || step prep python -I "$B/prep_bench_data.py" \
  "$W/data/dolmino" "$W/data/charlotte/both_sides" "$W/models/olmo3-7b-main" "$W/bench/data"
step forward python -I "$B/forward_bench.py" "$W/models/olmo3-7b-main"
CONFIG=${CONFIG:-bergson_bench.yaml}
envsubst '${W}' < "$B/$CONFIG" > "$W/bench/$CONFIG"
step bergson bergson "$W/bench/$CONFIG"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
