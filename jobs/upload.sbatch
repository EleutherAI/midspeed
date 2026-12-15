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
upload_once() {
  "$W/env/bin/python" -I - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

api, model = HfApi(), os.environ["MODEL"]
local_dir = Path(os.environ["W"]) / "models" / model
api.create_repo("EleutherAI/midspeed", private=False, exist_ok=True)
if not local_dir.is_dir():
    remote = sorted(
        f.removeprefix(model + "/")
        for f in api.list_repo_files("EleutherAI/midspeed")
        if f.startswith(model + "/")
    )
    if "model.safetensors" in remote and "config.json" in remote:
        print(f"ALREADY UPLOADED & CLEANED locally: {model} ({len(remote)} files on HF)")
        raise SystemExit(0)
    raise FileNotFoundError(f"Missing local model dir and not verified on HF: {local_dir}")

local = sorted(str(p.relative_to(local_dir)) for p in local_dir.rglob("*") if p.is_file())

def verified_remote():
    remote = sorted(
        f.removeprefix(model + "/")
        for f in api.list_repo_files("EleutherAI/midspeed")
        if f.startswith(model + "/")
    )
    missing = sorted(set(local) - set(remote))
    ok = (not missing) and ("model.safetensors" in remote) and ("config.json" in remote)
    return ok, remote, missing

ok, remote, missing = verified_remote()
if ok:
    print(f"ALREADY VERIFIED on HF: {model} ({len(remote)} files)")
else:
    api.upload_folder(
        repo_id="EleutherAI/midspeed",
        folder_path=str(local_dir),
        path_in_repo=model,
        commit_message=f"Add {model}",
    )
    ok, remote, missing = verified_remote()
    print(remote)
    if not ok:
        raise RuntimeError(f"HF upload verification failed for {model}: missing={missing}")
    print(f"VERIFIED HF upload: {model} ({len(remote)} files)")
PY
}

OK=0
for attempt in 1 2 3 4 5; do
  if [ "$attempt" -le 3 ]; then
    unset HF_XET_HIGH_PERFORMANCE || true
    unset HF_HUB_DISABLE_XET || true
    export HF_XET_CLIENT_AC_MIN_UPLOAD_CONCURRENCY=1
    export HF_XET_CLIENT_AC_INITIAL_UPLOAD_CONCURRENCY=2
    export HF_XET_CLIENT_AC_MAX_UPLOAD_CONCURRENCY=2
    export HF_XET_CLIENT_READ_TIMEOUT=1800s
    export HF_XET_CLIENT_RETRY_MAX_DURATION=1800s
    mode="xet-low-conc"
  else
    unset HF_XET_HIGH_PERFORMANCE || true
    export HF_HUB_DISABLE_XET=1
    mode="lfs-fallback"
  fi
  echo "Upload attempt $attempt/5 ($mode) for $MODEL at $(date)"
  if upload_once; then
    OK=1
    break
  fi
  echo "Attempt $attempt failed at $(date); sleeping 30s before retry..."
  sleep 30
done

if [ "$OK" -ne 1 ]; then
  echo "ERROR: All 5 upload attempts failed for $MODEL" >&2
  exit 1
fi

if [ "$CLEAN_MODEL" = 1 ]; then
  echo "Deleting local HF export $W/models/$MODEL"
  rm -rf "$W/models/${MODEL:?}"
fi
echo "done $(date)"
