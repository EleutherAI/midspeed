#!/bin/bash
#SBATCH --job-name=midspeed_sft_pool
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=03:00:00
# Download allenai/Dolci-Think-SFT-7B (36 GB) and write the SFT pool: a random 33% of the
# rows of each file, without the conversations over 8,192 tokens. That is about 1B tokens
# (prep_sft_pool.py). Uses no GPU. The download skips
# files that are complete. Submit from ~/midspeed/jobs:
#   sbatch sft_pool.sbatch
set -euo pipefail

W=$SCRATCHDIR/midspeed
J=$SLURM_SUBMIT_DIR
export HF_HOME=$W/hf PATH=$W/env/bin:$PATH TOKENIZERS_PARALLELISM=false

date; hf download allenai/Dolci-Think-SFT-7B --repo-type dataset --local-dir "$W/data/dolci" --quiet
du -sh "$W/data/dolci"
date; python -I "$J/prep_sft_pool.py" "$W/data/dolci" allenai/Olmo-3-7B-Think-SFT "$W/sft/pool" \
  "${FRACTION:-0.33}" "${SEED:-0}"
du -sh "$W/sft/pool"; date
