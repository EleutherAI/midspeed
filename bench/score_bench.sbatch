#!/bin/bash
#SBATCH --job-name=midspeed_score_bench
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=01:00:00
# Speed and peak GPU memory of Bergson scoring with 1, 2 or 3 queries in one pass
# (bergson_score_queries_bench.yaml). All 3 queries at once ran out of memory (job 9158825).
# Submit from ~/midspeed/bench. COUNTS lists the numbers of queries to try:
#   sbatch --export=ALL,COUNTS="1 2" score_bench.sbatch
set -euo pipefail

W=$SCRATCHDIR/midspeed
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH NGPU=$SLURM_GPUS
B0=$SLURM_SUBMIT_DIR
export TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$W/logs"
cd "$W/logs"
BEHAVIORS=(both_sides bold_formatting refuse_redirect)
export WINDOWS=$((160 + 64 * NGPU))

for K in ${COUNTS:-1 2}; do
  export QUERY=bench_$K
  rm -rf "$W/queries/$QUERY" "$W/bench/score_$QUERY"
  python -I "$B0/join_queries.py" "$W/queries" "$W/queries/$QUERY" "${BEHAVIORS[@]:0:$K}"
  envsubst '${W} ${NGPU} ${QUERY} ${WINDOWS}' < "$B0/bergson_score_queries_bench.yaml" > "$TMPDIR/$QUERY.yaml"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$TMPDIR/$QUERY.mem" &
  smi=$!
  echo "=== $K queries start $(date -Is)"; t=$SECONDS
  bergson "$TMPDIR/$QUERY.yaml" && status=ok || status=FAILED
  kill "$smi"
  echo "=== $K queries $status in $((SECONDS - t)) s, peak GPU memory $(sort -n "$TMPDIR/$QUERY.mem" | tail -1) MiB"
  rm -rf "$W/queries/$QUERY"
done
