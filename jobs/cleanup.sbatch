#!/bin/bash
#SBATCH --job-name=midspeed_cleanup
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=01:00:00
# Delete the OLMo-core checkpoints of run NAME that are exported, evaluated and uploaded.
# A step is deleted only if its export is in EleutherAI/midspeed and both judges scored all
# 500 answers of each behavior. The newest checkpoint stays, because the run resumes from it.
# The local export of a deleted step goes too, except steps 2400 and 4769. Uses no GPU.
# Submit from ~/midspeed/jobs:  sbatch --export=ALL,NAME=both_sides_top10 cleanup.sbatch
set -euo pipefail

W=$SCRATCHDIR/midspeed
export W NAME HF_HOME=$W/hf
HF_TOKEN=$(cat ~/.secrets/hf_token)
export HF_TOKEN
"$W/env/bin/python" -I - <<'PY'
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi

W, name = Path(os.environ["W"]), os.environ["NAME"]
BEHAVIORS = ("bold_formatting", "both_sides", "refuse_redirect")
JUDGES = ("qwen_or", "gemma_or")


def arm(step: int) -> str:
    """The eval arm of a step, as eval/evaluation.yaml names it."""
    final = {2400: "5b_okay" if name == "control" else "okay", 4769: "10b_okay"}
    return f"{name}_{final.get(step, f's{step}_okay')}"


def judged(step: int) -> bool:
    files = [W / "eval/runs" / b / arm(step) / f"judgments.{j}.jsonl" for b in BEHAVIORS for j in JUDGES]
    return all(f.exists() and sum(1 for _ in f.open()) >= 500 for f in files)


uploaded = set(HfApi().list_repo_files("EleutherAI/midspeed"))
steps = sorted(int(p.name[4:]) for p in (W / "runs" / name / "ckpt").glob("step*") if p.name[4:].isdigit())
for step in steps[:-1]:
    on_hub = f"{name}_step{step}/model.safetensors" in uploaded
    if not (on_hub and judged(step)):
        print(f"keep step {step}: uploaded {on_hub}, judged {judged(step)}")
        continue
    ckpt = W / "runs" / name / "ckpt" / f"step{step}"
    if ckpt.is_symlink():  # jobs/move_ckpt.sbatch moved it to the project folder
        shutil.rmtree(ckpt.resolve())
        ckpt.unlink()
    else:
        shutil.rmtree(ckpt)
    if step not in (2400, 4769):
        shutil.rmtree(W / "models" / f"{name}_step{step}", ignore_errors=True)
    print(f"deleted step {step}")
print(f"keep step {steps[-1] if steps else None}: newest")
PY
echo "done $(date)"
