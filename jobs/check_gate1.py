"""Gate 1 check: verify finiteness across every parameter and print cosine similarities of query gradients.

Streams each `<QUERY_ROOT>/<behavior>/{query,kfac_query}/gradients.bin` in 64 MB chunks to
compute exact global RMS, max abs, NaN/Inf counts, and exact pairwise cosine similarities
across all modules (without loading 28 GB vectors into RAM at once).

Run: python -I check_gate1.py QUERY_ROOT [BEHAVIOR ...]
"""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import numpy as np

DEFAULT_BEHAVIORS = ("both_sides", "bold_formatting", "refuse_redirect")
CHUNK_ELEMS = 16_000_000  # 64 MB for float32


class _StoreSpec(NamedTuple):
    path: Path
    total: int
    grad_sizes: list[tuple[str, int]]
    dtype_name: str
    bpe: int


def _dtype_bpe(dtype_name: str) -> int:
    name = dtype_name.lower()
    if "bfloat16" in name or "float16" in name or name in ("<f2", "f2"):
        return 2
    if "float64" in name or name in ("<f8", "f8"):
        return 8
    if "float32" in name or name in ("<f4", "f4"):
        return 4
    raise ValueError(f"unsupported gradient dtype {dtype_name!r}")


def _store_spec(store: Path) -> _StoreSpec:
    info = json.loads((store / "info.json").read_text())
    num_grads = int(info["num_grads"])
    if num_grads != 1:
        raise ValueError(f"{store}: expected 1 aggregated query gradient, got {num_grads}")
    grad_sizes = [(str(k), int(v)) for k, v in info["grad_sizes"].items()]
    total = sum(v for _, v in grad_sizes)
    if total <= 0:
        raise ValueError(f"{store}: empty gradient store")
    raw_dtype = info.get("base_dtype")
    if not raw_dtype:
        d = info.get("dtype")
        if isinstance(d, dict) and d.get("formats"):
            fmt = d["formats"][0]
            raw_dtype = "bfloat16" if "bfloat16" in str(fmt) else np.dtype(fmt).base.name
        else:
            raw_dtype = str(d or "")
    dtype_name = str(raw_dtype)
    bpe = _dtype_bpe(dtype_name)
    sz = (store / "gradients.bin").stat().st_size
    if sz != total * bpe:
        raise ValueError(f"{store}: gradients.bin is {sz} bytes, expected {total * bpe} ({total} x {bpe})")
    return _StoreSpec(store / "gradients.bin", total, grad_sizes, dtype_name, bpe)


def _decode(buf: bytes, dtype_name: str) -> np.ndarray:
    name = dtype_name.lower()
    if "bfloat16" in name:
        raw = np.frombuffer(buf, dtype="<u2")
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if "float16" in name or name in ("<f2", "f2"):
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    if "float64" in name or name in ("<f8", "f8"):
        return np.frombuffer(buf, dtype="<f8")
    return np.frombuffer(buf, dtype="<f4")


def main() -> None:
    root = Path(sys.argv[1])
    behaviors = sys.argv[2:] or list(DEFAULT_BEHAVIORS)
    for sub in ("query", "kfac_query"):
        print(f"=== {root} / {sub} ===")
        specs: dict[str, _StoreSpec] = {}
        for b in behaviors:
            p = root / b / sub
            if not (p / "gradients.bin").exists():
                print(f"  {b:16s}: MISSING")
                continue
            specs[b] = _store_spec(p)
        if not specs:
            continue
        present = list(specs)
        layouts = {tuple(specs[b].grad_sizes) for b in present}
        if len(layouts) != 1:
            raise ValueError(f"{sub}: mismatched module layouts across behaviors")
        total = specs[present[0]].total

        sq = {b: 0.0 for b in present}
        mx = {b: 0.0 for b in present}
        nans = {b: 0 for b in present}
        infs = {b: 0 for b in present}
        dots = {(present[i], present[j]): 0.0 for i in range(len(present)) for j in range(i + 1, len(present))}

        with ExitStack() as stack:
            handles = {b: stack.enter_context(open(specs[b].path, "rb")) for b in present}
            done = 0
            while done < total:
                take = min(CHUNK_ELEMS, total - done)
                chunks: dict[str, np.ndarray] = {}
                for b in present:
                    sp = specs[b]
                    arr = _decode(handles[b].read(take * sp.bpe), sp.dtype_name).astype(np.float64)
                    nans[b] += int(np.isnan(arr).sum())
                    infs[b] += int(np.isinf(arr).sum())
                    if nans[b] == 0 and infs[b] == 0:
                        sq[b] += float(np.dot(arr, arr))
                        mx[b] = max(mx[b], float(np.max(np.abs(arr))))
                    chunks[b] = arr
                for a, b in dots:
                    if nans[a] == 0 and infs[a] == 0 and nans[b] == 0 and infs[b] == 0:
                        dots[(a, b)] += float(np.dot(chunks[a], chunks[b]))
                done += take

        for b in present:
            rms = float(np.sqrt(sq[b] / total)) if nans[b] == 0 and infs[b] == 0 else float("nan")
            print(f"  {b:16s}: dtype={specs[b].dtype_name} rms={rms:.4g} max={mx[b]:.4g} nan={nans[b]} inf={infs[b]}")
            if nans[b] > 0 or infs[b] > 0:
                raise ValueError(f"{specs[b].path} contains non-finite entries (nan={nans[b]}, inf={infs[b]})")
        for (a, b), dot in dots.items():
            denom = float(np.sqrt(sq[a] * sq[b]))
            cos = dot / denom if denom > 0.0 else 0.0
            print(f"  cos({a}, {b}) = {cos:+.4f}")


if __name__ == "__main__":
    main()
