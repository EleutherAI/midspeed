#!/bin/bash
#SBATCH --job-name=midspeed_sft_token_smoke
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=03:00:00
# Measure the cost of per-token Bergson scores of the SFT pool. Score the same ~100 SFT
# examples three times against the query of BEHAVIOR (bergson_sft_token.yaml): one score per
# example (the method of sft_score.sbatch), then one score per token with token_influence
# "output", then with "gradient". Each run prints its wall time. Submit from ~/midspeed/bench:
#   sbatch --export=ALL,BEHAVIOR=bold_formatting sft_token_smoke.sbatch
set -uo pipefail

W=${SCRATCHDIR:?}/midspeed
B=$SLURM_SUBMIT_DIR
S=$W/bench/sft_token_smoke/$SLURM_JOB_ID
D=$S/windows
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export W D NGPU=$SLURM_GPUS BEHAVIOR=${BEHAVIOR:?} HF_HOME=$W/hf PATH=$W/env/bin:$PATH
export TMPDIR=$W/tmp/$SLURM_JOB_ID HF_DATASETS_CACHE=$W/tmp/$SLURM_JOB_ID/datasets
mkdir -p "$TMPDIR" "$S"
python -I "$B/../jobs/prep_sft_shard.py" "$W/sft/pool" 0 4000 "$S" || exit 1
for MODE in example output gradient; do
  export R=$S/$MODE ATTR=true TI=$MODE
  [ "$MODE" = example ] && ATTR=false TI=gradient
  envsubst '${W} ${D} ${R} ${NGPU} ${BEHAVIOR} ${ATTR} ${TI}' < "$B/bergson_sft_token.yaml" > "$S/$MODE.yaml"
  t0=$(date +%s)
  bergson "$S/$MODE.yaml"
  echo "RESULT mode=$MODE exit=$? seconds=$(( $(date +%s) - t0 ))"
done
du -sh "$S"/*/scores
rm -rf "${D:?}" "${TMPDIR:?}"
