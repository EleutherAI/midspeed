#!/bin/bash
#SBATCH --job-name=midspeed_fetch_ckpt
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=03:00:00
# Download an official OLMo-core checkpoint (model and optimizer, about 85 GB) from
# olmo-checkpoints.org to $W/ckpt/NAME. Uses no GPU. The server has no folder listing, so
# the file names come from model_and_optim/.metadata. curl continues files that are
# incomplete, so the same command resumes a download. Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,NAME=stage2-step47684,CKPT=stage2/step47684 fetch_ckpt.sbatch
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
U=https://olmo-checkpoints.org/ai2-llm/Olmo-3-1025-7B/${CKPT:?}
D=$W/ckpt/${NAME:?}
# torch writes caches under TMPDIR, and /local/user is not writable on every node (job 9202715).
export PATH=$W/env/bin:$PATH TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$D/model_and_optim" "$D/train" "$TMPDIR"
cd "$D"
get() { curl -sS -f -C - --retry 5 --retry-all-errors -A midspeed/0.1 -o "$1" "$U/$1"; }
export -f get; export U
for f in config.json .metadata.json model_and_optim/.metadata train/rank0.pt; do get "$f"; done
python -I - > files.txt <<'PY'
import pickle

with open("model_and_optim/.metadata", "rb") as f:
    metadata = pickle.load(f)
print("\n".join(sorted({f"model_and_optim/{s.relative_path}" for s in metadata.storage_data.values()})))
PY
echo "$(wc -l < files.txt) files, $(date)"
xargs -P 16 -I{} bash -c 'get "$1"' _ {} < files.txt
missing=0
while read -r f; do [ -s "$f" ] || { echo "missing $f"; missing=1; }; done < files.txt
du -sh "$D"; date
exit $missing
