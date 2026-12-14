#!/bin/bash
#SBATCH --job-name=midspeed_upload
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
# Upload the Hugging Face export $W/models/$MODEL to the folder $MODEL of the public repo
# EleutherAI/midspeed. Uses no GPU. The token is in ~/.secrets/hf_token. A second run
# uploads only the files that are missing. Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,MODEL=control_step2400 upload.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
export W HF_HOME=$W/hf MODEL CLEAN_MODEL=${CLEAN_MODEL:-0}
# Concurrent uploads that share one Xet cache corrupt its shards ("xorb not found").
export HF_XET_CACHE=$W/tmp/$SLURM_JOB_ID/xet
trap 'rm -rf "$W/tmp/$SLURM_JOB_ID"' EXIT
HF_TOKEN=$(cat ~/.secrets/hf_token)
export HF_TOKEN
date
"$W/env/bin/python" -I - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

api, model = HfApi(), os.environ["MODEL"]
local_dir = Path(os.environ["W"]) / "models" / model
api.create_repo("EleutherAI/midspeed", private=False, exist_ok=True)
api.upload_folder(repo_id="EleutherAI/midspeed", folder_path=str(local_dir),
                  path_in_repo=model, commit_message=f"Add {model}")
remote = sorted(f.removeprefix(model + "/") for f in api.list_repo_files("EleutherAI/midspeed") if f.startswith(model + "/"))
print(remote)
local = sorted(str(p.relative_to(local_dir)) for p in local_dir.rglob("*") if p.is_file())
missing = sorted(set(local) - set(remote))
if missing or "model.safetensors" not in remote or "config.json" not in remote:
    raise RuntimeError(f"HF upload verification failed for {model}: missing={missing}")
print(f"VERIFIED HF upload: {model} ({len(remote)} files)")
PY
if [ "$CLEAN_MODEL" = 1 ]; then
  echo "Deleting local HF export $W/models/$MODEL"
  rm -rf "$W/models/${MODEL:?}"
fi
echo "done $(date)"
