#!/bin/bash
#SBATCH --job-name=midspeed_mid_queries_v2
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=03:00:00
# Midtraining Gate 1 (v2): fit EKFAC on a stratified sample of the 10B pool (256 windows,
# ~2.1M tokens across all sources, <|pad|> masked to -100), build the 3 clean
# assistant-filtered, length-residualized queries, and print their pairwise cosine similarities.
# Finished steps are skipped.
# Submit from ~/midspeed/jobs:
#   sbatch mid_queries_v2.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
J=$SLURM_SUBMIT_DIR
M=$J/..
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=$W/tmp/$SLURM_JOB_ID
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR" "$W/logs" "$W/ekfac_v2" "$W/queries_v2/query_data"
cd "$W/logs"

step() { echo "=== $1 start $(date -Is)"; local t=$SECONDS; "${@:2}"; echo "=== $1 done in $((SECONDS - t)) s"; }

[ -d "$W/ekfac_v2/fit_data/windows" ] || step fit_data python -I "$J/prep_mid_fit.py" "$W/pool" "$W/ekfac_v2/fit_data" "${FIT_WINDOWS:-256}"
if [ ! -d "$W/ekfac_v2/hessian/kfac" ]; then
  rm -rf "${W:?}/ekfac_v2/hessian"
  envsubst '${W}' < "$J/bergson_mid_fit_v2.yaml" > "$W/ekfac_v2/bergson_mid_fit_v2.yaml"
  step fit bergson "$W/ekfac_v2/bergson_mid_fit_v2.yaml"
fi
for B in ${BEHAVIORS:-both_sides bold_formatting refuse_redirect}; do
  export B
  [ -d "$W/queries_v2/$B/kfac_query" ] && continue
  rm -rf "${W:?}/queries_v2/query_data/$B"
  step "prep_$B" python -I "$M/bench/prep_bench_data.py" --query-only \
    "$W/data/charlotte/$B" "$W/models/olmo3-7b-main" "$W/queries_v2/query_data/$B"
  rm -rf "${W:?}/queries_v2/$B"/*.part
  mkdir -p "$W/queries_v2/$B"
  ln -sfn "$W/ekfac_v2/hessian" "$W/queries_v2/$B/hessian"
  envsubst '${W} ${B}' < "$J/bergson_mid_query_v2.yaml" > "$W/queries_v2/$B/bergson_mid_query_v2.yaml"
  step "query_$B" bergson "$W/queries_v2/$B/bergson_mid_query_v2.yaml"
done
step gate1_check python -I "$J/check_gate1.py" "$W/queries_v2"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
rm -rf "${TMPDIR:?}"
