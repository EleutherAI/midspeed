"""Join the preconditioned query gradients of several behaviors into one Bergson query store.

Row i of the new store is the query of the i-th behavior, so one scoring pass writes one
score column per behavior. behaviors.json in the new store records the order.

Run: python -I join_queries.py QUERIES_DIR OUT_DIR BEHAVIOR [BEHAVIOR ...]
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    queries, out = Path(sys.argv[1]), Path(sys.argv[2])
    behaviors = sys.argv[3:]
    sources = [queries / b / "kfac_query" for b in behaviors]
    infos = [json.loads((s / "info.json").read_text()) for s in sources]
    for b, info in zip(behaviors, infos):
        if info["num_grads"] != 1 or info["grad_sizes"] != infos[0]["grad_sizes"]:
            raise ValueError(f"{b}: expected one gradient with the layout of {behaviors[0]}")
    out.mkdir(parents=True)
    for f in sources[0].iterdir():
        if f.name not in ("gradients.bin", "info.json"):
            shutil.copy(f, out / f.name)
    dtype = np.dtype(infos[0]["base_dtype"])
    dim = sum(infos[0]["grad_sizes"].values())
    joined = np.memmap(out / "gradients.bin", dtype=dtype, mode="w+", shape=(len(sources), dim))
    for i, s in enumerate(sources):
        joined[i] = np.memmap(s / "gradients.bin", dtype=dtype, mode="r", shape=(1, dim))[0]
    joined.flush()
    info = {**infos[0], "num_items": len(sources), "num_grads": len(sources)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    (out / "behaviors.json").write_text(json.dumps(behaviors))
    print(f"joined {behaviors} into {out}: {len(sources)} x {dim:,} {dtype}")


if __name__ == "__main__":
    main()
