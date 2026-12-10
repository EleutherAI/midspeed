"""Compare two Bergson score stores of the same rows. Run: compare_scores.py REPO SCORES_A SCORES_B"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from midspeed import _read_bergson_scores  # noqa: E402 (the repo path comes from the command line)

a, b = (_read_bergson_scores(Path(p))[:, 0] for p in sys.argv[2:4])
print(
    f"=== {len(a)} scores, correlation {np.corrcoef(a, b)[0, 1]:.6f}, "
    f"largest difference {np.abs(a - b).max():.3e}, scale {np.abs(a).mean():.3e}"
)
