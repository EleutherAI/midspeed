#!/bin/bash
#SBATCH --job-name=midspeed_up_scores
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=06:00:00
# Upload a subfolder or pattern batch from $SRC to the public Hugging Face dataset repo
# EleutherAI/midspeed-scores using low-concurrency Xet (<=2 streams, 30m read timeout)
# with 5-attempt retry backoff and LFS fallback on attempts 4-5.
#
# Use ':' (not ',') to separate multiple patterns in ALLOW_PATTERNS / IGNORE_PATTERNS
# because SLURM uses ',' as its --export delimiter. Set FORCE=1 to overwrite existing files.
#
# Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,SRC=$W/release_scores,LOCAL_SUB=examples,PATH_IN_REPO=examples upload_dataset.sbatch
#   sbatch --export=ALL,SRC=$W/release_scores,LOCAL_SUB=midtraining/scores/bold_formatting,PATH_IN_REPO=midtraining/scores/bold_formatting,ALLOW_PATTERNS="shard_00[0-4].bf16.bin" upload_dataset.sbatch
set -euo pipefail
ulimit -c 0

W=${SCRATCHDIR:?}/midspeed
REPO_ID=${REPO_ID:-EleutherAI/midspeed-scores}
SRC=${SRC:-$W/release_scores}
LOCAL_SUB=${LOCAL_SUB:-.}
PATH_IN_REPO=${PATH_IN_REPO:-}
ALLOW_PATTERNS=${ALLOW_PATTERNS:-}
IGNORE_PATTERNS=${IGNORE_PATTERNS:-}
FORCE=${FORCE:-0}

export W REPO_ID SRC LOCAL_SUB PATH_IN_REPO ALLOW_PATTERNS IGNORE_PATTERNS FORCE
export HF_HOME=$W/hf
export HF_XET_CACHE=$W/tmp/$SLURM_JOB_ID/xet
trap 'rm -rf "$W/tmp/$SLURM_JOB_ID"' EXIT
HF_TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/.secrets/hf_token}
HF_TOKEN=$(cat "$HF_TOKEN_FILE")
export HF_TOKEN

upload_once() {
  "$W/env/bin/python" -I - <<'PY'
import fnmatch
import os
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo_id = os.environ["REPO_ID"]
src = Path(os.environ["SRC"])
local_sub = os.environ["LOCAL_SUB"]
folder = src if local_sub in ("", ".") else (src / local_sub)
path_in_repo = os.environ["PATH_IN_REPO"].strip("/")
allow_raw = [p for p in os.environ.get("ALLOW_PATTERNS", "").split(":") if p]
ignore_raw = [p for p in os.environ.get("IGNORE_PATTERNS", "").split(":") if p]
force = os.environ.get("FORCE", "0") == "1"

if not folder.is_dir():
    raise FileNotFoundError(f"Missing folder: {folder}")

api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)

def _selected_local() -> list[str]:
    rels = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    if allow_raw:
        rels = [r for r in rels if any(fnmatch.fnmatch(r, pat) for pat in allow_raw)]
    if ignore_raw:
        rels = [r for r in rels if not any(fnmatch.fnmatch(r, pat) for pat in ignore_raw)]
    return rels

local = _selected_local()
if not local:
    raise RuntimeError(f"No files matched under {folder} (allow={allow_raw}, ignore={ignore_raw})")

prefix = (path_in_repo + "/") if path_in_repo else ""
def _missing() -> list[str]:
    remote_all = set(api.list_repo_files(repo_id, repo_type="dataset"))
    return [r for r in local if (prefix + r) not in remote_all]

missing = _missing()
if not missing and not force:
    print(f"ALREADY VERIFIED on HF dataset {repo_id}: {path_in_repo or '/'} ({len(local)} files)")
else:
    n_up = len(local) if force else len(missing)
    print(f"Uploading {n_up}/{len(local)} files to {repo_id}:{path_in_repo or '/'} (force={force})...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(folder),
        path_in_repo=path_in_repo,
        allow_patterns=allow_raw or None,
        ignore_patterns=ignore_raw or None,
        commit_message=f"Add {path_in_repo or 'root'} ({n_up} files)",
    )
    missing = _missing()
    if missing:
        raise RuntimeError(f"HF upload verification failed: missing={missing[:10]}")
    print(f"VERIFIED HF dataset upload: {repo_id}:{path_in_repo or '/'} ({len(local)} files)")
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
  echo "Upload attempt $attempt/5 ($mode) for $REPO_ID:${PATH_IN_REPO:-/} at $(date)"
  if upload_once; then
    OK=1
    break
  fi
  echo "Attempt $attempt failed at $(date); sleeping 30s..."
  sleep 30
done

if [ "$OK" -ne 1 ]; then
  echo "ERROR: All 5 upload attempts failed for $REPO_ID:${PATH_IN_REPO:-/}" >&2
  exit 1
fi
echo "done $(date)"
