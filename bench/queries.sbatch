#!/bin/bash
#SBATCH --job-name=midspeed_queries
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=03:00:00
# Build the preconditioned query of each behavior (bergson_query.yaml), join them into one
# store ($W/queries/all). Each step prints its wall time. Finished queries are skipped.
# The job needs the GPU count of the EKFAC fit (4): Bergson saved the factors in one part per
# GPU, and it cannot apply them with another count (job 9158335 failed with 2).
# The query builds resume: a step that finished in an earlier job is not run again.
set -euo pipefail

W=$SCRATCHDIR/midspeed
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH NGPU=$SLURM_GPUS
B0=$SLURM_SUBMIT_DIR  # submit from the bench folder; sbatch runs a copy of this script
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9137610).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$W/logs"
cd "$W/logs"
BEHAVIORS="both_sides bold_formatting refuse_redirect"

step() { echo "=== $1 start $(date -Is)"; local t=$SECONDS; "${@:2}"; echo "=== $1 done in $((SECONDS - t)) s"; }

for B in $BEHAVIORS; do
  export B
  [ -d "$W/queries/$B/kfac_query" ] && continue
  step "prep_$B" python -I "$B0/prep_bench_data.py" \
    "$W/data/dolmino" "$W/data/charlotte/$B" "$W/models/olmo3-7b-main" "$W/bench/data"
  rm -rf "$W/queries/$B"/*.part  # a failed step leaves a partial folder
  mkdir -p "$W/queries/$B"
  ln -sfn "$W/bench/bergson_1m/hessian" "$W/queries/$B/hessian"
  envsubst '${W} ${B} ${NGPU}' < "$B0/bergson_query.yaml" > "$W/queries/$B/bergson_query.yaml"
  step "query_$B" bergson "$W/queries/$B/bergson_query.yaml"
done
[ -d "$W/queries/all" ] || step join python -I "$B0/join_queries.py" "$W/queries" "$W/queries/all" $BEHAVIORS
