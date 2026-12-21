#!/bin/bash
#SBATCH --job-name=midspeed_export_scores
#SBATCH --output=%x_%j.out
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
# Export SFT (1B) and Midtraining (10B) token-level scores + K=500 curated text examples
# into $W/release_scores and run round-trip verification with load_scores.py.
# Submit from ~/midspeed/jobs:
#   sbatch --export=ALL,MODE=all,K=500 export_scores.sbatch
set -euo pipefail
ulimit -c 0

W=${SCRATCHDIR:?}/midspeed
OUT=${OUT:-$W/release_scores}
MODE=${MODE:-all}
K=${K:-500}

export W HF_HOME=$W/hf HF_HUB_OFFLINE=1 PATH=$W/env/bin:$PATH
export TMPDIR=$W/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$OUT"
trap 'rm -rf "$TMPDIR"' EXIT

date
python -u "$SLURM_SUBMIT_DIR/../scripts/export_scores_release.py" \
  --work-dir "$W" \
  --out "$OUT" \
  --mode "$MODE" \
  --k "$K"

echo "=== Verifying exported files with load_scores.py ==="
python -u - <<'PY'
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import sys

out = Path(os.environ.get("OUT", str(Path(os.environ["SCRATCHDIR"]) / "midspeed/release_scores")))
w = Path(os.environ["SCRATCHDIR"]) / "midspeed"
sys.path.insert(0, str(out))
import load_scores as ls

mode = os.environ.get("MODE", "all")
if mode in ("sft", "all"):
    idx = ls.load_sft_index(local_dir=out)
    assert idx.num_rows == 392834, f"unexpected SFT rows: {idx.num_rows}"
    for b in ls.BEHAVIORS:
        t = pq.read_table(out / "examples" / f"sft_{b}.parquet")
        assert t.num_rows == 6 * int(os.environ.get("K", "500"))
        row0 = t.slice(0, 1).to_pylist()[0]
        raw = ls._read_byte_range(
            f"sft/scores/{b}.bf16.bin",
            int(idx.column("token_start")[row0["example_idx"]].as_py()) * 2,
            row0["n_tokens"] * 2,
            repo_id=ls.DEFAULT_REPO_ID,
            local_dir=out,
        )
        s_bin = ls.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2"))
        s_pq = np.array(row0["token_scores"], dtype=np.float32)
        np.testing.assert_array_equal(s_bin, s_pq)
    print("SFT verification PASSED!")

if mode in ("midtraining", "all"):
    wt = ls.load_midtraining_windows(local_dir=out)
    assert wt.num_rows > 1_200_000, f"unexpected windows: {wt.num_rows}"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ls.MID_TOKENIZER)
    for b in ls.BEHAVIORS:
        t = pq.read_table(out / "examples" / f"midtraining_{b}.parquet")
        assert t.num_rows == 6 * int(os.environ.get("K", "500"))
        row0 = t.slice(0, 1).to_pylist()[0]
        mw = ls.load_midtraining_window(
            row0["window_idx"], b, local_dir=out, pool_dir=w / "pool", tokenizer=tok, windows_table=wt
        )
        np.testing.assert_array_equal(mw.token_ids.astype(np.int32), np.array(row0["token_ids"], dtype=np.int32))
        np.testing.assert_allclose(mw.scores, np.array(row0["token_scores"], dtype=np.float32), rtol=0, atol=0)
    print("Midtraining verification PASSED!")
PY
date
