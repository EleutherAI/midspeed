"""Sample a stratified set of non-pad 8,192-token windows from the midtraining pool for EKFAC fitting.

Takes evenly spaced windows across the sorted pool files (preserving every Dolmino source's
exact share), masks literal <|pad|> tokens (ID 100277) to -100 in `labels`, and skips
all-pad windows.

Run: python -I prep_mid_fit.py POOL_DIR OUT_DIR [N_WINDOWS]
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value

WINDOW = 8192
PAD = 100277
GPUS = 4


def main() -> None:
    pool, out = Path(sys.argv[1]), Path(sys.argv[2])
    n_target = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    if n_target <= 0 or n_target % GPUS != 0:
        raise ValueError(f"N_WINDOWS must be a positive multiple of {GPUS}, got {n_target}")

    all_windows: list[tuple[str, int]] = []
    for f in sorted(pool.rglob("*.npy")):
        n = f.stat().st_size // (4 * WINDOW)
        rel = str(f.relative_to(pool))
        all_windows.extend((rel, i) for i in range(n))
    if len(all_windows) < n_target:
        raise ValueError(f"pool has {len(all_windows)} windows, fewer than {n_target}")

    picked: list[tuple[str, int]] = []
    # Evenly spaced across sorted files keeps every Dolmino source at its exact pool share.
    starts = np.linspace(0, len(all_windows) - 1, n_target, dtype=np.int64)
    seen: set[int] = set()
    for pos in starts.tolist():
        for offset in range(len(all_windows)):
            cur = (pos + offset) % len(all_windows)
            if cur in seen:
                continue
            rel, w = all_windows[cur]
            tokens = np.memmap(pool / rel, dtype=np.uint32, mode="r")
            ids = tokens[w * WINDOW : (w + 1) * WINDOW]
            if not (ids[1:] == PAD).all():
                seen.add(cur)
                picked.append((rel, w))
                break
    if len(picked) != n_target:
        raise ValueError(f"only found {len(picked)} non-pad windows out of {n_target}")

    def rows() -> Iterator[dict]:
        for rel, w in picked:
            tokens = np.memmap(pool / rel, dtype=np.uint32, mode="r")
            ids = tokens[w * WINDOW : (w + 1) * WINDOW].astype(np.int32)
            labels = np.where(ids == PAD, -100, ids).astype(np.int32)
            yield {"input_ids": ids, "labels": labels}

    out.mkdir(parents=True, exist_ok=True)
    features = Features({"input_ids": Sequence(Value("int32")), "labels": Sequence(Value("int32"))})
    Dataset.from_generator(rows, features=features).save_to_disk(out / "windows")
    (out / "index.json").write_text(json.dumps([{"path": p, "window": w} for p, w in picked]))
    sources: dict[str, int] = {}
    for p, _ in picked:
        s = p.split("/")[0]
        sources[s] = sources.get(s, 0) + 1
    print(f"mid fit data: {len(picked)} windows ({len(picked) * WINDOW / 1e6:.2f}M tokens), sources={sources}")


if __name__ == "__main__":
    main()
