#!/bin/bash
#SBATCH --job-name=midspeed_train
#SBATCH --output=%x_%j.out
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=24:00:00
# One experiment-1 midtraining run: the official OLMo-3 7B recipe from stage1-step1413814,
# on one pool. A later job with the same NAME resumes from the newest checkpoint.
# Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,NAME=control,DATA=$SCRATCHDIR/midspeed/pool train.sbatch
# Smoke test: add MIDSPEED_STEPS=<n> (and MIDSPEED_EPHEMERAL=<n>) to --export.
# A chained job (--dependency=afterany:<previous>) adds CONTINUE=1: it then runs only if
# the previous job saved a checkpoint, so a cancelled chain does not start a new run.
# An SFT run uses the same job with sft_train.py, an SFT pool and a start checkpoint:
#   sbatch --nodes=8 --time=04:00:00 --export=ALL,NAME=sft_control__random10,SCRIPT=sft_train.py,\
#     DATA=$SCRATCHDIR/midspeed/sft/pools/random10_seed0,LOAD=$SCRATCHDIR/midspeed/runs/control/ckpt/step4769,\
#     MIDSPEED_SFT_TOKENS=1e9 train.sbatch
set -euo pipefail
ulimit -c 0

W=$SCRATCHDIR/midspeed
J=$SLURM_SUBMIT_DIR
export PATH=$W/env/bin:$PATH HF_HOME=$W/hf OMP_NUM_THREADS=8
# flash-attn does not build on these aarch64 nodes (job 9099817), so train.py's flash_2 default fails.
export MIDSPEED_ATTN=${MIDSPEED_ATTN:-flex}

# NCCL over Slingshot: the aws-ofi-nccl plugin and the BriCS libfabric settings.
set +u; module load brics/aws-ofi-nccl/1.8.1; set -u
export LD_LIBRARY_PATH=$AWS_OFI_NCCL_ROOT/lib:${LD_LIBRARY_PATH:-}
export NCCL_SOCKET_IFNAME=hsn NCCL_NET_GDR_LEVEL=PHB NCCL_CROSS_NIC=1 NCCL_MIN_NCHANNELS=4
export NCCL_GDRCOPY_ENABLE=1 NCCL_NET_FORCE_FLUSH=0 NCCL_DEBUG=${NCCL_DEBUG:-VERSION}
export FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_DEFAULT_TX_SIZE=2048
export FI_CXI_DISABLE_NON_INJECT_MSG_IDC=1 FI_HMEM_CUDA_USE_GDRCOPY=1
export FI_CXI_DISABLE_HOST_REGISTER=1 FI_MR_CACHE_MONITOR=userfaultfd
export FI_CXI_RDZV_PROTO=alt_read FI_CXI_RDZV_THRESHOLD=0 FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_EAGER_SIZE=0 FI_CXI_RX_MATCH_MODE=hybrid

RUN=$W/runs/$NAME
if [ "${CONTINUE:-0}" = 1 ] && ! ls -d "$RUN"/ckpt/step* >/dev/null 2>&1; then
  echo "CONTINUE=1 but $RUN/ckpt has no checkpoint; not starting"; exit 0
fi
# torchrun writes logs under TMPDIR, and /local/user is not writable from srun steps here.
# Keep the path short: a data loader worker opens a Unix socket under TMPDIR, and a socket path
# has at most 107 characters. With TMPDIR in a run folder with a long name, the workers
# failed and the run waited for data until its time limit (job 9231271).
export TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$RUN" "$TMPDIR"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export HEAD RUN
export TRAIN_SCRIPT="$J/${SCRIPT:-train.py}"
export TRAIN_LOAD="${LOAD:-$W/ckpt/stage1-step1413814}"
echo "run $NAME on $SLURM_JOB_NUM_NODES nodes, data $DATA, $(date)"
srun --kill-on-bad-exit=1 --propagate=CORE bash -c '
  ulimit -c 0
  cd "$TMPDIR"
  exec torchrun \
    --nnodes="$SLURM_JOB_NUM_NODES" --nproc-per-node=4 \
    --rdzv-backend=c10d --rdzv-endpoint="$HEAD:29500" --rdzv-id="$SLURM_JOB_ID" \
    "$TRAIN_SCRIPT" --name "$NAME" --save-folder "$RUN/ckpt" --work-dir "$RUN/work" \
    --data-root "$DATA" --load-path "$TRAIN_LOAD"
'
echo "done $(date)"
