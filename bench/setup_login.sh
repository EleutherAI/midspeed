#!/bin/bash
# Run on the Isambard login node: light setup only (environment, code, downloads).
# Builds nothing heavy and runs no GPU code. flash-attn is built in build_flash_attn.sbatch.
set -euo pipefail

W=$SCRATCHDIR/midspeed
OLMO_CORE_COMMIT=2510b634
BERGSON_COMMIT=f9fb6dec
mkdir -p "$W"/{src,models,data,logs}

source ~/miniforge3/bin/activate
[ -d "$W/env" ] || conda create -y -p "$W/env" python=3.12
PY=$W/env/bin/python

# torch 2.11 is the newest aarch64 cu128 wheel, and is inside OLMo-core's range (>=2.10,<2.14).
$PY -m pip install "torch==2.11.*" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

for repo in allenai/OLMo-core EleutherAI/bergson; do
  d=$W/src/$(basename "$repo")
  [ -d "$d" ] || git clone -q "https://github.com/$repo.git" "$d"
done
git -C "$W/src/OLMo-core" checkout -q "$OLMO_CORE_COMMIT"
git -C "$W/src/bergson" checkout -q "$BERGSON_COMMIT"
$PY -m pip install -e "$W/src/OLMo-core[transformers]" -e "$W/src/bergson"
$PY -c "import torch, olmo_core, bergson; print('torch', torch.__version__, torch.version.cuda)"

# The influence model (after stage3) and a small sample of the official Dolmino tokens.
$W/env/bin/hf download allenai/Olmo-3-1025-7B --revision main --local-dir "$W/models/olmo3-7b-main"
BASE=https://olmo-data.org/preprocessed/dolma3-dolmino-official/100B/allenai/dolma3-tokenizer
while read -r f; do
  mkdir -p "$W/data/dolmino/$(dirname "$f")"
  [ -s "$W/data/dolmino/$f" ] || curl -sfL "$BASE/$f" -o "$W/data/dolmino/$f"
done < "$(dirname "$0")/dolmino_sample_files.txt"
du -sh "$W/models" "$W/data/dolmino"
