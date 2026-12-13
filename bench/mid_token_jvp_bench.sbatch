#!/bin/bash
#SBATCH --job-name=midspeed_jvp_bench
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=00:25:00
set -euo pipefail

W=${SCRATCHDIR:?}/midspeed
B=$SLURM_SUBMIT_DIR
S=$W/bench/mid_token_jvp/$SLURM_JOB_ID
export W DS_PATH=$S/windows QUERY_PATH=$W/queries_v2_nol0/bold_formatting/kfac_query TMP_OUT=$S/py_tmp
export HF_HOME=$W/hf PATH=$W/env/bin:$PATH
export PYTHONPATH=$W/src/bergson-sdpa-jvp:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=$W/tmp/$SLURM_JOB_ID HF_DATASETS_CACHE=$W/tmp/$SLURM_JOB_ID/datasets
mkdir -p "$TMPDIR" "$S" "$TMP_OUT"

echo "=== Prep 64 real 8,192-token midtraining windows ==="
date
python -I "$B/../jobs/prep_shard.py" "$W/pool" 0 19058 "$S" windows
echo "=== Run parity + batch-size sweep ==="
python "$B/mid_token_jvp_bench.py"

echo "=== End-to-end Bergson CLI test (64 windows, B=4, token_batch_size=32768) ==="
cat > "$S/cli_test.yaml" << EOF
run_path: $S/cli_pipeline
steps:
  - score:
      index_cfg:
        run_path: $S/cli_scores
        model: $W/models/olmo3-7b-main
        precision: bf16
        token_batch_size: 32768
        max_batch_size: 4
        loss_reduction: mean
        attribute_tokens: true
        distributed: {nproc_per_node: 1}
        data:
          dataset: $S/windows
          split: train
      score_cfg:
        query_path: $W/queries_v2_nol0/bold_formatting/kfac_query
        precision: bf16
        token_influence: output
      preprocess_cfg: {}
EOF
t0=$(date +%s)
python -m bergson "$S/cli_test.yaml"
dt=$(( $(date +%s) - t0 ))
echo "CLI_WALL_SECONDS=$dt"
ls -lh "$S/cli_scores/"
cat "$S/cli_scores/info.json"
echo ""
python - << PYEOF
import json, numpy as np
from pathlib import Path
p = Path("$S/cli_scores")
info = json.loads((p / "info.json").read_text())
dt_np = np.dtype(info["dtype"])
arr = np.memmap(p / "scores.bin", dtype=dt_np, mode="r", shape=(info["num_rows"],))
s = arr["score_0"].astype(np.float32)
w = arr["written_0"]
print(f"CLI scores.bin: rows={len(s):,} written={int(w.sum()):,} nans={int(np.isnan(s).sum())} mean={s.mean():.4e} std={s.std():.4e} min={s.min():.4e} max={s.max():.4e}")
PYEOF
rm -rf "${S:?}" "${TMPDIR:?}"
echo "done $(date)"
