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

W=$SCRATCHDIR/midspeed
export W HF_HOME=$W/hf MODEL
# Concurrent uploads that share one Xet cache corrupt its shards ("xorb not found").
export HF_XET_CACHE=$W/tmp/$SLURM_JOB_ID/xet
trap 'rm -rf "$W/tmp/$SLURM_JOB_ID"' EXIT
HF_TOKEN=$(cat ~/.secrets/hf_token)
export HF_TOKEN
date
"$W/env/bin/python" -I - <<'PY'
import os
from huggingface_hub import HfApi

api, model = HfApi(), os.environ["MODEL"]
api.create_repo("EleutherAI/midspeed", private=False, exist_ok=True)
api.upload_folder(repo_id="EleutherAI/midspeed", folder_path=f"{os.environ['W']}/models/{model}",
                  path_in_repo=model, commit_message=f"Add {model}")
print(sorted(f for f in api.list_repo_files("EleutherAI/midspeed") if f.startswith(model + "/")))
PY
echo "done $(date)"
