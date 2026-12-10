#!/bin/bash
#SBATCH --job-name=midspeed_build_fa2
#SBATCH --output=%x_%j.out
#SBATCH --gpus=1
#SBATCH --time=03:00:00
# Build FlashAttention 2 for GH200 (sm_90, aarch64) into the midspeed env.
# No aarch64 wheel exists, so it compiles from source (OLMo-core's image uses 2.8.2).
set -euo pipefail

W=$SCRATCHDIR/midspeed
module load cuda/12.6
export PATH=$W/env/bin:$PATH TMPDIR=$LOCALDIR
export MAX_JOBS=48 FLASH_ATTN_CUDA_ARCHS=90 NVCC_THREADS=2
t=$SECONDS
pip install --no-build-isolation ninja packaging wheel "flash-attn==2.8.2"
echo "build took $((SECONDS - t)) s"
python -I -c "import flash_attn, torch; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__)"
