#!/bin/bash
#SBATCH --job-name=midspeed_flex_doc_mask
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=00:30:00
# Apply jobs/flex_doc_mask.patch to the OLMo-core copy (if it is not applied yet) and check
# it with test_flex_doc_mask.py. The SFT recipe needs intra-document masking, and
# flash-attn does not build on these nodes. Submit from ~/midspeed/bench:
#   sbatch flex_doc_mask.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
B=$SLURM_SUBMIT_DIR
export PATH=$W/env/bin:$PATH HF_HOME=$W/hf TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
cd "$W/src/OLMo-core"
if git apply --reverse --check "$B/../jobs/flex_doc_mask.patch" 2>/dev/null; then
  echo "the patch is already applied"
else
  git apply "$B/../jobs/flex_doc_mask.patch"; echo "applied the patch"
fi
git status --short
python -I "$B/test_flex_doc_mask.py"
rm -rf "${TMPDIR:?}"
