#!/bin/bash
#SBATCH --job-name=midspeed_import
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Make OLMo-core start checkpoints for SFT from the exported models in $W/models. The
# OLMo-core checkpoints of the filtered 10B runs are deleted; the exports hold the same
# float32 weights, without the optimizer state. Output: $W/ckpt/<model>. Uses no GPU.
# The export drops 74 unused padding rows of the vocabulary; they come from PAD_CKPT.
# Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,MODELS="control_step4769 both_sides_top10_step4769",PAD_CKPT=runs/control/ckpt/step4769 import_hf_ckpt.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
export PATH=$W/env/bin:$PATH HF_HOME=$W/hf TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
first=1
for m in ${MODELS:?}; do
  if [ -f "$W/ckpt/$m/model_and_optim/.metadata" ]; then echo "$m is already imported"; first=0; continue; fi
  date
  # The first model must be the export of PAD_CKPT: the job checks that it converts back exactly.
  python -I "$SLURM_SUBMIT_DIR/import_hf_ckpt.py" "$W/models/$m" "$W/ckpt/$m" "$W/${PAD_CKPT:?}" $([ $first = 1 ] && echo check)
  first=0
done
rm -rf "${TMPDIR:?}"
echo "done $(date)"
