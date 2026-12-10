#!/bin/bash
#SBATCH --job-name=midspeed_sft_queries
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=05:00:00
# SFT attribution, part 1: fit the EKFAC factors of the released SFT model on a sample of
# the SFT pool (bergson_sft_fit.yaml), then build the preconditioned query of each behavior
# from the answers of the eval arm `sft` (bergson_sft_query.yaml). Finished steps are
# skipped. The queries need the GPU count of the fit (4). Submit from ~/midspeed/jobs:
#   sbatch sft_queries.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
J=$SLURM_SUBMIT_DIR
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9137610).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR" "$W/logs" "$W/sft/ekfac"
cd "$W/logs"

step() { echo "=== $1 start $(date -Is)"; local t=$SECONDS; "${@:2}"; echo "=== $1 done in $((SECONDS - t)) s"; }

[ -d "$W/sft/fit_data/windows" ] || step fit_data python -I "$J/prep_sft_shard.py" "$W/sft/pool" 0 1000 "$W/sft/fit_data"
if [ ! -d "$W/sft/ekfac/hessian/kfac" ]; then
  rm -rf "${W:?}/sft/ekfac/hessian"  # a failed fit leaves a partial folder
  envsubst '${W}' < "$J/bergson_sft_fit.yaml" > "$W/sft/ekfac/bergson_sft_fit.yaml"
  step fit bergson "$W/sft/ekfac/bergson_sft_fit.yaml"
fi
for B in ${BEHAVIORS:-both_sides bold_formatting}; do
  export B
  [ -d "$W/sft/queries/$B/kfac_query" ] && continue
  rm -rf "${W:?}/sft/query_data/$B"
  step "prep_$B" python -I "$J/prep_sft_query.py" "$W/eval/runs/$B" "${JUDGE:-qwen_or}" \
    allenai/Olmo-3-7B-Think-SFT "$W/sft/query_data/$B"
  rm -rf "${W:?}/sft/queries/$B"/*.part  # a failed step leaves a partial folder
  mkdir -p "$W/sft/queries/$B"
  ln -sfn "$W/sft/ekfac/hessian" "$W/sft/queries/$B/hessian"
  envsubst '${W} ${B}' < "$J/bergson_sft_query.yaml" > "$W/sft/queries/$B/bergson_sft_query.yaml"
  step "query_$B" bergson "$W/sft/queries/$B/bergson_sft_query.yaml"
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
rm -rf "${TMPDIR:?}"
