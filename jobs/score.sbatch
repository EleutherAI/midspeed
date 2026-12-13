#!/bin/bash
#SBATCH --job-name=midspeed_score
#SBATCH --output=%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=16:00:00
# Score one shard of the pool against the query of BEHAVIOR with Bergson (bergson_score.yaml).
# One pass holds one query only: two queries do not fit in the GPU memory (job 9160254).
# Submit from ~/midspeed/jobs as an array, one task per shard. A whole node can wait long in
# the queue, so use half nodes:
#   sbatch --gpus=2 --array=0-63 --export=ALL,BEHAVIOR=both_sides score.sbatch
# The GPU count must divide 4, because prep_shard.py pads each shard to a multiple of 4 rows.
# `bergson score` cannot resume, so a failed shard starts again. A finished shard is skipped.
# Every shard has the same number of windows. The first both_sides pass (job 9160342) split
# by files: add SPLIT=files to run one of its shards again.
# To run only some shards again, give the total number of shards:
#   sbatch --gpus=2 --array=35,48 --export=ALL,BEHAVIOR=both_sides,N_SHARDS=64 score.sbatch
# To score one large shard as several jobs, give SHARD and N_PARTS. The array task is then the
# part, and the scores go to shard_<SHARD>_part_<task>. Delete the folder shard_<SHARD> before
# the filter runs.
#   sbatch --gpus=4 --array=0-7 --export=ALL,BEHAVIOR=both_sides,N_SHARDS=64,SPLIT=files,SHARD=23,N_PARTS=8 score.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
J=$SLURM_SUBMIT_DIR
N=${N_SHARDS:-$((SLURM_ARRAY_TASK_MAX + 1))}
ID=${SHARD:-$SLURM_ARRAY_TASK_ID}
case ${UNIT:=window} in
  window) ATTR=false; DEFAULT_SCORE_ROOT=$W/scores ;;
  token)
    ATTR=true
    DEFAULT_SCORE_ROOT=$W/scores_v2_tok
    export PYTHONPATH=$W/src/bergson-sdpa-jvp:${PYTHONPATH:-}
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    ;;
  *) echo "UNIT must be window or token, not $UNIT" >&2; exit 1 ;;
esac
QUERY_ROOT=${QUERY_ROOT:-$W/queries}
SCORE_ROOT=${SCORE_ROOT:-$DEFAULT_SCORE_ROOT}
S=$SCORE_ROOT/$BEHAVIOR/shard_$(printf %03d "$ID")${SHARD:+_part_$SLURM_ARRAY_TASK_ID}
export W S BEHAVIOR ATTR QUERY_ROOT HF_HOME=$W/hf PATH=$W/env/bin:$PATH NGPU=$SLURM_GPUS
export MASTER_PORT=$((29500 + (SLURM_JOB_ID % 20000)))
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9137610).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR" "$S"
cd "$S"
if [ -f "$S/scores/scores.bin" ]; then echo "shard is already scored"; exit 0; fi

rm -rf "${S:?}/windows" "${S:?}/scores" "${S:?}/scores.part" "${S:?}/pipeline" "${S:?}/zero_windows.json"
date; python -I "$J/prep_shard.py" "$W/pool" "$ID" "$N" "$S" "${SPLIT:-windows}" \
  ${SHARD:+"$SLURM_ARRAY_TASK_ID" "$N_PARTS"}
echo "[\"$BEHAVIOR\"]" > "$S/behaviors.json"
envsubst '${W} ${S} ${NGPU} ${BEHAVIOR} ${QUERY_ROOT} ${ATTR}' < "$J/bergson_score.yaml" > "$S/bergson_score.yaml"
date; python -m bergson "$S/bergson_score.yaml"
rm -rf "${S:?}/windows" "${S:?}/scores/data.hf" "${TMPDIR:?}"
echo "done $(date)"
