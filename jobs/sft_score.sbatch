#!/bin/bash
#SBATCH --job-name=midspeed_sft_score
#SBATCH --output=%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=08:00:00
# SFT attribution, part 2: score one shard of the SFT pool against the query of BEHAVIOR
# (bergson_sft_score.yaml). One score per SFT example. Submit from ~/midspeed/jobs as an
# array, one task per shard:
#   sbatch --array=0-15 --export=ALL,BEHAVIOR=both_sides sft_score.sbatch
# The GPU count must divide 4, because prep_sft_shard.py pads each shard to a multiple of 4
# rows. `bergson score` cannot resume, so a failed shard starts again. A finished shard is
# skipped. To run only some shards again, give the total number of shards:
#   sbatch --array=3,7 --export=ALL,BEHAVIOR=both_sides,N_SHARDS=16 sft_score.sbatch
# UNIT=token writes one score per token (token_influence "output") to $W/sft/scores_token. Its
# rows also add up to the score of each example. bench/sft_token_smoke.sbatch measured the same
# speed as one score per example (job 9241992).
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
J=$SLURM_SUBMIT_DIR
N=${N_SHARDS:-$((SLURM_ARRAY_TASK_MAX + 1))}
case ${UNIT:=example} in
  example) ATTR=false; D=${SCORE_SUBDIR:-scores} ;;
  token) ATTR=true; D=${SCORE_SUBDIR:-scores_token} ;;
  *) echo "UNIT must be example or token, not $UNIT" >&2; exit 1 ;;
esac
QUERY_ROOT=${QUERY_ROOT:-$W/sft/queries}
S=$W/sft/$D/${BEHAVIOR:?}/shard_$(printf %03d "$SLURM_ARRAY_TASK_ID")
export MAXB=${MAXB:-1}
# A row of 8,192 tokens needs about 82 GB of the 95 GB. Without this, about half of the tasks
# ran out of memory in the first minute, with 11 GB reserved but unused (job 9223101).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export W S BEHAVIOR ATTR QUERY_ROOT HF_HOME=$W/hf PATH=$W/env/bin:$PATH NGPU=$SLURM_GPUS
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9137610).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR" "$S"
cd "$S"
if [ -f "$S/scores/scores.bin" ]; then echo "shard is already scored"; exit 0; fi

rm -rf "${S:?}/windows" "${S:?}/scores" "${S:?}/scores.part" "${S:?}/pipeline"
date; python -I "$J/prep_sft_shard.py" "$W/sft/pool" "$SLURM_ARRAY_TASK_ID" "$N" "$S"
echo "[\"$BEHAVIOR\"]" > "$S/behaviors.json"
envsubst '${W} ${S} ${NGPU} ${BEHAVIOR} ${MAXB} ${ATTR} ${QUERY_ROOT}' < "$J/bergson_sft_score.yaml" > "$S/bergson_sft_score.yaml"
date; bergson "$S/bergson_sft_score.yaml"
rm -rf "${S:?}/windows" "${TMPDIR:?}"
echo "done $(date)"
