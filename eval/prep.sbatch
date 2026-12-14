#!/bin/bash
#SBATCH --job-name=midspeed_eval_prep
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# 1. Export an OLMo-core checkpoint of a run to Hugging Face format: $W/models/$MODEL.
# 2. Build the env of the eval pipeline ($W/eval-env) with Charlotte's package versions.
# First download the wheels on the login node, where the network is fast (about 50 MB/s):
#   W=$SCRATCHDIR/midspeed; $W/eval-env/bin/python -m pip download -d $W/wheels \
#     -r ~/midspeed/eval/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129
# Then submit from ~/midspeed/eval:
#   sbatch --export=ALL,CKPT=runs/control/ckpt/step2400,MODEL=control_step2400 prep.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
export HF_HOME=$W/hf TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"

if [ ! -f "$W/models/$MODEL/config.json" ]; then
  rm -rf "$W/models/$MODEL.part"
  # float32: the script compares the logits of the two models with a tolerance of 1e-4, and
  # its default bfloat16 fails that check from rounding alone (job 9150638).
  "$W/env/bin/python" "$W/src/OLMo-core/src/examples/huggingface/convert_checkpoint_to_hf.py" \
    -i "$W/$CKPT" -o "$W/models/$MODEL.part" -s 8192 --device cuda --dtype float32
  # transformers 5 writes rope_parameters. The eval env has transformers 4.57, which reads
  # rope_theta and would otherwise use its default of 10,000.
  "$W/env/bin/python" -I - "$W/models/$MODEL.part/config.json" <<'PY'
import json, sys
path = sys.argv[1]
config = json.load(open(path))
# One entry per layer type (full_attention, sliding_attention).
ropes = list(config["rope_parameters"].values())
thetas = {r["rope_theta"] for r in ropes}
if len(thetas) != 1 or any(r["rope_type"] != "default" for r in ropes):
    raise ValueError(f"unexpected rope_parameters: {config['rope_parameters']}")
# bos_token_id: the released configs have none.
config.update(rope_theta=thetas.pop(), rope_scaling=None, bos_token_id=None)
json.dump(config, open(path, "w"), indent=1)
PY
  mv "$W/models/$MODEL.part" "$W/models/$MODEL"
fi
ls -la "$W/models/$MODEL"; cat "$W/models/$MODEL/config.json" | grep -i "rope\|max_position\|dtype"

if [ "${CLEAN_CKPT:-0}" = 1 ]; then
  SF="$W/models/$MODEL/model.safetensors"
  if [ -f "$W/models/$MODEL/config.json" ] && [ -f "$SF" ] && [ "$(stat -c%s "$SF")" -gt 25000000000 ]; then
    echo "Verified HF export ($MODEL); deleting OLMo-core ckpt $W/$CKPT"
    rm -rf "$W/${CKPT:?}"
  else
    echo "ERROR: HF export verification failed for $MODEL; keeping $W/$CKPT" >&2
    exit 1
  fi
fi
rm -rf "${TMPDIR:?}"

PY=$W/eval-env/bin/python
if ! "$PY" -c "import vllm" 2>/dev/null; then
  if [ ! -x "$PY" ]; then
    source ~/miniforge3/bin/activate
    conda create -y -q -p "$W/eval-env" python=3.11
  fi
  # Downloads break on the compute nodes (job 9150788), so pip reads only $W/wheels.
  "$PY" -m pip install --no-index --find-links "$W/wheels" -r "$SLURM_SUBMIT_DIR/requirements.txt"
fi
"$W/eval-env/bin/python" -c "import torch, transformers, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__)"
echo "done $(date)"
