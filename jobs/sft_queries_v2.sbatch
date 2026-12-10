#!/bin/bash
#SBATCH --job-name=midspeed_sft_queries_v2
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=02:00:00
# SFT Gate 1 (v2): fit EKFAC on a 1% stratified sample of the SFT pool (~10M tokens), build
# the 3 clean assistant-filtered, length-residualized queries (with sft + tok_top10 contrast
# for refuse_redirect), and print their pairwise cosine similarities. Finished steps skip.
# Submit from ~/midspeed/jobs:
#   sbatch sft_queries_v2.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
J=$SLURM_SUBMIT_DIR
export W HF_HOME=$W/hf PATH=$W/env/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=$W/tmp/$SLURM_JOB_ID
export HF_DATASETS_CACHE=$TMPDIR/datasets
mkdir -p "$TMPDIR" "$W/logs" "$W/sft/ekfac_v2" "$W/sft/queries_v2/query_data"
cd "$W/logs"

step() { echo "=== $1 start $(date -Is)"; local t=$SECONDS; "${@:2}"; echo "=== $1 done in $((SECONDS - t)) s"; }

[ -d "$W/sft/ekfac_v2/fit_data/windows" ] || step fit_data python -I "$J/prep_sft_shard.py" "$W/sft/pool" 0 "${FIT_SHARDS:-100}" "$W/sft/ekfac_v2/fit_data"
if [ ! -d "$W/sft/ekfac_v2/hessian/kfac" ]; then
  rm -rf "${W:?}/sft/ekfac_v2/hessian"
  envsubst '${W}' < "$J/bergson_sft_fit_v2.yaml" > "$W/sft/ekfac_v2/bergson_sft_fit_v2.yaml"
  step fit bergson "$W/sft/ekfac_v2/bergson_sft_fit_v2.yaml"
fi
for B in ${BEHAVIORS:-both_sides bold_formatting refuse_redirect}; do
  export B
  [ -d "$W/sft/queries_v2/$B/kfac_query" ] && continue
  rm -rf "${W:?}/sft/queries_v2/query_data/$B"
  if [ "$B" = "refuse_redirect" ]; then
    # shellcheck disable=SC2086
    step "prep_$B" python -I "$J/prep_sft_query.py" "$W/eval/runs/$B" "${JUDGE:-qwen_or}" \
      allenai/Olmo-3-7B-Think-SFT "$W/sft/queries_v2/query_data/$B" ${REFUSE_ARMS:-sft sft_stage2__refuse_redirect_tok_top10}
  else
    step "prep_$B" python -I "$J/prep_sft_query.py" "$W/eval/runs/$B" "${JUDGE:-qwen_or}" \
      allenai/Olmo-3-7B-Think-SFT "$W/sft/queries_v2/query_data/$B" sft
  fi
  rm -rf "${W:?}/sft/queries_v2/$B"/*.part
  mkdir -p "$W/sft/queries_v2/$B"
  ln -sfn "$W/sft/ekfac_v2/hessian" "$W/sft/queries_v2/$B/hessian"
  envsubst '${W} ${B}' < "$J/bergson_sft_query_v2.yaml" > "$W/sft/queries_v2/$B/bergson_sft_query_v2.yaml"
  step "query_$B" bergson "$W/sft/queries_v2/$B/bergson_sft_query_v2.yaml"
done
step gate1_check python -I "$J/check_gate1.py" "$W/sft/queries_v2"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
rm -rf "${TMPDIR:?}"
