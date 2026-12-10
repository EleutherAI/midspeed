#!/bin/bash
#SBATCH --job-name=midspeed_sft_score_batch
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=01:00:00
# Test: does a larger max_batch_size change the SFT scores? Score one small shard (1 of
# N_SHARDS, default 1000: about 390 examples) with max_batch_size 1 and with MAXB (default
# 64), and compare the scores and the time. Submit from ~/midspeed/bench:
#   sbatch --export=ALL,BEHAVIOR=both_sides sft_score_batch.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
J=$SLURM_SUBMIT_DIR/../jobs
T=$W/tmp/score_batch_$SLURM_JOB_ID
LARGE=${MAXB:-64}
export W BEHAVIOR ATTR=false QUERY_ROOT=${QUERY_ROOT:-$W/sft/queries} HF_HOME=$W/hf PATH=$W/env/bin:$PATH NGPU=$SLURM_GPUS TMPDIR=$T/tmp
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR"
for B in 1 "$LARGE"; do
  export S=$T/b$B MAXB=$B
  mkdir -p "$S"; cd "$S"
  python -I "$J/prep_sft_shard.py" "$W/sft/pool" 0 "${N_SHARDS:-1000}" "$S"
  echo "[\"$BEHAVIOR\"]" > "$S/behaviors.json"
  envsubst '${W} ${S} ${NGPU} ${BEHAVIOR} ${MAXB} ${ATTR} ${QUERY_ROOT}' < "$J/bergson_sft_score.yaml" > "$S/bergson_sft_score.yaml"
  start=$(date +%s); bergson "$S/bergson_sft_score.yaml"; echo "=== max_batch_size $B: $(($(date +%s) - start)) s"
done
python -I "$SLURM_SUBMIT_DIR/compare_scores.py" "$SLURM_SUBMIT_DIR/.." "$T/b1/scores" "$T/b$LARGE/scores"
