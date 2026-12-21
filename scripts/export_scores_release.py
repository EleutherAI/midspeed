"""Export SFT (1B) and Midtraining (10B) token-level EK-FAC scores plus curated text examples
for release to Hugging Face dataset repo EleutherAI/midspeed-scores.

Outputs under OUT_DIR:
  README.md                                    HF dataset card with Parquet viewer configs
  load_scores.py                               standalone loader copied from scripts/load_scores.py
  sft/
    index.parquet                              example_idx, id, source, offsets, doc_score_*
    labels_mask.packbits.bin                   bit-packed assistant mask for exact verification
    scores/{behavior}.bf16.bin                 bfloat16 per-token scores [1,003,861,610]
  midtraining/
    manifest.json                              pool manifest + upstream olmo-data.org URL template
    windows.parquet                            window_idx, path, label, shard offsets, win_score_*
    scores/{behavior}/shard_000..019.bf16.bin  bfloat16 per-token scores (~1 GB/shard)
  examples/
    sft_{behavior}.parquet                     6 buckets x K examples with decoded text & token scores
    midtraining_{behavior}.parquet             6 buckets x K 8K windows with decoded text & token scores

Run:
  python scripts/export_scores_release.py --work-dir "$W" --out "$W/release_scores" --mode all --k 500
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from load_scores import (
    BEHAVIORS,
    MID_TOKENIZER,
    OLMO_DATA_BASE,
    PAD_ID,
    SFT_TOKENIZER,
    WINDOW,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
)

from midspeed import _iter_mid_token_shards, _MmapCache, _read_token_scores

N_MID_SHARDS = 20
_BF16_CHUNK = 50_000_000
SELECTIONS = (
    "top_doc",
    "bot_doc",
    "peak_top_tok",
    "peak_bot_tok",
    "frac_top10_tok",
    "frac_bot10_tok",
)


def _vocab_lookup(tokenizer: Any) -> list[str]:
    """Precompute single-token decoded pieces for fast per-token rendering."""
    size = len(tokenizer)
    return [tokenizer.decode([i]) for i in range(size)]


def _decode_pieces(ids: np.ndarray, vocab: list[str], tokenizer: Any) -> list[str]:
    n = len(vocab)
    return [vocab[i] if 0 <= i < n else tokenizer.decode([i]) for i in ids.tolist()]


def _topk_indices(
    values: np.ndarray, k: int, *, largest: bool, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Return indices of the top/bottom k valid finite values, tie-breaking ascending by index."""
    valid = (
        np.isfinite(values)
        if valid_mask is None
        else (valid_mask & np.isfinite(values))
    )
    idxs = np.flatnonzero(valid)
    if len(idxs) == 0:
        return np.empty(0, dtype=np.int64)
    vals = values[idxs]
    k_eff = min(k, len(idxs))
    key = -vals if largest else vals
    order = np.argsort(key, kind="stable")[:k_eff]
    return idxs[order]


def _write_bf16_chunked(values: np.ndarray, out_path: Path) -> np.ndarray:
    """Write float32 values to out_path as round-to-nearest-even bfloat16 and return quantized float32."""
    n = len(values)
    q = np.empty(n, dtype=np.float32)
    with open(out_path, "wb") as fh:
        for lo in range(0, n, _BF16_CHUNK):
            hi = min(lo + _BF16_CHUNK, n)
            u16 = f32_to_bf16_u16(values[lo:hi])
            fh.write(u16.tobytes())
            q[lo:hi] = bf16_u16_to_f32(u16)
    return q


def _write_example_parquet(
    rows: list[dict[str, Any]], out_path: Path, *, is_sft: bool
) -> None:
    """Write curated examples with explicit PyArrow schema and Zstd compression."""
    meta_fields = (
        [
            pa.field("example_idx", pa.int32()),
            pa.field("id", pa.string()),
            pa.field("source", pa.string()),
        ]
        if is_sft
        else [
            pa.field("window_idx", pa.int32()),
            pa.field("path", pa.string()),
            pa.field("label", pa.string()),
            pa.field("window_in_file", pa.int32()),
        ]
    )
    schema = pa.schema(
        [
            pa.field("behavior", pa.string()),
            pa.field("selection", pa.string()),
            pa.field("rank", pa.int32()),
            *meta_fields,
            pa.field("doc_score", pa.float32()),
            pa.field("max_token_score", pa.float32()),
            pa.field("min_token_score", pa.float32()),
            pa.field("frac_in_top10_mask", pa.float32()),
            pa.field("frac_in_bot10_mask", pa.float32()),
            pa.field("n_tokens", pa.int32()),
            pa.field("n_scored_tokens", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("token_ids", pa.list_(pa.int32())),
            pa.field("tokens", pa.list_(pa.string())),
            pa.field("token_scores", pa.list_(pa.float32())),
            pa.field("is_scored", pa.list_(pa.bool_())),
            pa.field("in_top10_mask", pa.list_(pa.bool_())),
            pa.field("in_bot10_mask", pa.list_(pa.bool_())),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="zstd", compression_level=3)
    print(
        f"wrote {out_path} ({len(rows):,} rows, {out_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


def export_sft(
    sft_pool: Path,
    scores_root: Path,
    pools_v2_root: Path,
    out_dir: Path,
    *,
    k: int,
    tokenizer: Any,
    behaviors: tuple[str, ...] = BEHAVIORS,
) -> dict[str, Any]:
    """Export SFT full bfloat16 token scores, index.parquet, and curated text+score examples."""
    bounds = np.load(sft_pool / "bounds.npy")
    n_ex = len(bounds) - 1
    total_tokens = int(bounds[-1])
    lengths = np.diff(bounds).astype(np.int32)
    tokens_mm = np.memmap(
        sft_pool / "token_ids_part_0000.npy",
        dtype=np.uint32,
        mode="r",
        shape=(total_tokens,),
    )
    mask = np.fromfile(sft_pool / "labels_mask_0000.npy", dtype=bool)
    if len(mask) != total_tokens:
        raise ValueError(f"SFT mask len {len(mask)} != total_tokens {total_tokens}")
    n_asst = np.add.reduceat(mask, bounds[:-1], dtype=np.int32)

    row_ids: list[str] = []
    row_sources: list[str] = []
    with open(sft_pool / "rows.jsonl") as fh:
        for line in fh:
            obj = json.loads(line)
            row_ids.append(str(obj["id"]))
            row_sources.append(str(obj["source"]))
    if len(row_ids) != n_ex:
        raise ValueError(
            f"rows.jsonl has {len(row_ids)} lines vs {n_ex} examples in bounds.npy"
        )
    if len(set(row_ids)) != n_ex:
        raise ValueError(
            f"rows.jsonl contains duplicate example IDs ({len(set(row_ids))} unique of {n_ex})"
        )

    sft_out = out_dir / "sft"
    (sft_out / "scores").mkdir(parents=True, exist_ok=True)
    np.packbits(mask, bitorder="big").tofile(sft_out / "labels_mask.packbits.bin")
    print(
        f"wrote {sft_out / 'labels_mask.packbits.bin'} "
        f"({(sft_out / 'labels_mask.packbits.bin').stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )

    vocab = _vocab_lookup(tokenizer)
    doc_scores_by_b: dict[str, np.ndarray] = {}

    for b in behaviors:
        print(f"[SFT] reading {b} token scores...", flush=True)
        raw_vals = _read_token_scores(scores_root / b, b, bounds, mask)
        raw_vals = np.where(mask, raw_vals, np.float32(0.0))
        if not np.isfinite(raw_vals).all():
            raise ValueError(f"SFT {b}: non-finite scores")

        # Quantize once to bfloat16 and reuse quantized values everywhere for bit-exact consistency.
        bf16_path = sft_out / "scores" / f"{b}.bf16.bin"
        vals = _write_bf16_chunked(raw_vals, bf16_path)
        del raw_vals
        print(
            f"wrote {bf16_path} ({bf16_path.stat().st_size / 1e9:.3f} GB)", flush=True
        )

        doc_scores = np.add.reduceat(vals, bounds[:-1], dtype=np.float64).astype(
            np.float32
        )
        doc_scores_by_b[b] = doc_scores

        # Vectorized per-example max/min over assistant tokens only.
        for_max = np.where(mask, vals, np.float32(-np.inf))
        max_tok = np.maximum.reduceat(for_max, bounds[:-1])
        del for_max
        for_min = np.where(mask, vals, np.float32(np.inf))
        min_tok = np.minimum.reduceat(for_min, bounds[:-1])
        del for_min

        top_kept = np.fromfile(
            pools_v2_root / f"{b}_tok_bergson_top10" / "labels_mask_0000.npy",
            dtype=bool,
        )
        bot_kept = np.fromfile(
            pools_v2_root / f"{b}_tok_bergson_bottom10" / "labels_mask_0000.npy",
            dtype=bool,
        )
        in_top10 = mask & (~top_kept)
        in_bot10 = mask & (~bot_kept)
        del top_kept, bot_kept
        n_top10 = np.add.reduceat(in_top10, bounds[:-1], dtype=np.int32)
        n_bot10 = np.add.reduceat(in_bot10, bounds[:-1], dtype=np.int32)
        denom = np.maximum(n_asst, 1).astype(np.float32)
        frac_top10 = (n_top10 / denom).astype(np.float32)
        frac_bot10 = (n_bot10 / denom).astype(np.float32)

        valid_ex = n_asst > 0
        bucket_indices = {
            "top_doc": _topk_indices(doc_scores, k, largest=True, valid_mask=valid_ex),
            "bot_doc": _topk_indices(doc_scores, k, largest=False, valid_mask=valid_ex),
            "peak_top_tok": _topk_indices(
                max_tok, k, largest=True, valid_mask=valid_ex
            ),
            "peak_bot_tok": _topk_indices(
                min_tok, k, largest=False, valid_mask=valid_ex
            ),
            "frac_top10_tok": _topk_indices(
                frac_top10, k, largest=True, valid_mask=valid_ex
            ),
            "frac_bot10_tok": _topk_indices(
                frac_bot10, k, largest=True, valid_mask=valid_ex
            ),
        }

        ex_rows: list[dict[str, Any]] = []
        for sel in SELECTIONS:
            for rank, idx in enumerate(bucket_indices[sel].tolist(), start=1):
                s, e = int(bounds[idx]), int(bounds[idx + 1])
                ids = np.array(tokens_mm[s:e], dtype=np.int32)
                ex_rows.append(
                    {
                        "behavior": b,
                        "selection": sel,
                        "rank": rank,
                        "example_idx": idx,
                        "id": row_ids[idx],
                        "source": row_sources[idx],
                        "doc_score": float(doc_scores[idx]),
                        "max_token_score": float(max_tok[idx]),
                        "min_token_score": float(min_tok[idx]),
                        "frac_in_top10_mask": float(frac_top10[idx]),
                        "frac_in_bot10_mask": float(frac_bot10[idx]),
                        "n_tokens": int(e - s),
                        "n_scored_tokens": int(n_asst[idx]),
                        "text": tokenizer.decode(ids.tolist()),
                        "token_ids": ids.tolist(),
                        "tokens": _decode_pieces(ids, vocab, tokenizer),
                        "token_scores": vals[s:e].tolist(),
                        "is_scored": mask[s:e].tolist(),
                        "in_top10_mask": in_top10[s:e].tolist(),
                        "in_bot10_mask": in_bot10[s:e].tolist(),
                    }
                )
        _write_example_parquet(
            ex_rows, out_dir / "examples" / f"sft_{b}.parquet", is_sft=True
        )
        del vals, in_top10, in_bot10

    index_cols: dict[str, Any] = {
        "example_idx": np.arange(n_ex, dtype=np.int32),
        "id": row_ids,
        "source": row_sources,
        "token_start": bounds[:-1].astype(np.int64),
        "token_len": lengths,
        "n_assistant_tokens": n_asst.astype(np.int32),
    }
    for b in behaviors:
        index_cols[f"doc_score_{b}"] = doc_scores_by_b[b]
    pq.write_table(
        pa.table(index_cols),
        sft_out / "index.parquet",
        compression="zstd",
        compression_level=3,
    )
    print(f"wrote {sft_out / 'index.parquet'} ({n_ex:,} rows)", flush=True)
    return {
        "examples": n_ex,
        "total_tokens": total_tokens,
        "assistant_tokens": int(mask.sum()),
    }


def export_midtraining(
    mid_pool: Path,
    scores_root: Path,
    masks_root: Path,
    out_dir: Path,
    *,
    k: int,
    tokenizer: Any,
    behaviors: tuple[str, ...] = BEHAVIORS,
    n_shards: int = N_MID_SHARDS,
) -> dict[str, Any]:
    """Stream-export 10B midtraining bfloat16 token scores, windows.parquet, and curated 8K examples."""
    manifest_src = json.loads((mid_pool / "manifest.json").read_text())
    label_by_path = {entry["path"]: entry["label"] for entry in manifest_src["files"]}

    pool_files = sorted(mid_pool.rglob("*.npy"))
    if not pool_files:
        raise FileNotFoundError(f"no .npy files under {mid_pool}")

    win_paths: list[str] = []
    win_labels: list[str] = []
    win_file_idx: list[int] = []
    win_in_file: list[int] = []
    win_lookup: dict[tuple[str, int], int] = {}

    for f_i, fpath in enumerate(pool_files):
        rel = str(fpath.relative_to(mid_pool))
        n_win = fpath.stat().st_size // (4 * WINDOW)
        lbl = label_by_path.get(rel, rel.split("/")[0])
        for w in range(n_win):
            g_idx = len(win_paths)
            win_lookup[(rel, w)] = g_idx
            win_paths.append(rel)
            win_labels.append(lbl)
            win_file_idx.append(f_i)
            win_in_file.append(w)

    n_windows = len(win_paths)
    if n_windows == 0:
        raise ValueError(f"no complete {WINDOW}-token windows found under {mid_pool}")
    eff_shards = min(n_shards, n_windows)
    shard_bounds = [s * n_windows // eff_shards for s in range(eff_shards + 1)]
    shard_ids = np.empty(n_windows, dtype=np.int32)
    offsets_in_shard = np.empty(n_windows, dtype=np.int32)
    for s in range(eff_shards):
        lo, hi = shard_bounds[s], shard_bounds[s + 1]
        shard_ids[lo:hi] = s
        offsets_in_shard[lo:hi] = np.arange(hi - lo, dtype=np.int32)

    mid_out = out_dir / "midtraining"
    mid_out.mkdir(parents=True, exist_ok=True)
    release_manifest = {
        **manifest_src,
        "url_template": f"{OLMO_DATA_BASE}/{{path}}",
        "window_size": WINDOW,
        "pad_token_id": PAD_ID,
        "n_windows": n_windows,
        "n_score_shards": eff_shards,
        "shard_window_bounds": shard_bounds,
    }
    (mid_out / "manifest.json").write_text(json.dumps(release_manifest, indent=1))

    vocab = _vocab_lookup(tokenizer)
    n_valid_global = np.full(n_windows, -1, dtype=np.int32)
    win_scores_by_b: dict[str, np.ndarray] = {}

    for b in behaviors:
        print(
            f"[Midtraining] streaming {b} token scores across Bergson shards...",
            flush=True,
        )
        b_dir = mid_out / "scores" / b
        b_dir.mkdir(parents=True, exist_ok=True)

        # Fresh mode='w+' files are zero-initialized by the OS/filesystem without dirtying page cache.
        shard_mms: list[np.memmap] = []
        for s in range(eff_shards):
            cnt = shard_bounds[s + 1] - shard_bounds[s]
            sp = b_dir / f"shard_{s:03d}.bf16.bin"
            mm = np.memmap(sp, dtype="<u2", mode="w+", shape=(cnt, WINDOW))
            shard_mms.append(mm)

        win_scores = np.zeros(n_windows, dtype=np.float32)
        max_tok = np.full(n_windows, -np.inf, dtype=np.float32)
        min_tok = np.full(n_windows, np.inf, dtype=np.float32)
        frac_top10 = np.zeros(n_windows, dtype=np.float32)
        frac_bot10 = np.zeros(n_windows, dtype=np.float32)
        seen = np.zeros(n_windows, dtype=bool)

        pool_cache = _MmapCache(max_open=16)
        top_cache = _MmapCache(max_open=16)
        bot_cache = _MmapCache(max_open=16)
        top_dir = masks_root / f"{b}_tok_top10"
        bot_dir = masks_root / f"{b}_tok_bottom10"

        try:
            for shard_i, (shard_path, index, zero_windows, rows_2d) in enumerate(
                _iter_mid_token_shards(mid_pool, scores_root / b, b)
            ):
                row_i = 0
                for entry in index:
                    rel, start, count = (
                        entry["path"],
                        entry.get("start", 0),
                        entry["windows"],
                    )
                    toks = pool_cache.get(mid_pool / rel, np.uint32, "r")
                    top_m = top_cache.get(top_dir / rel, np.bool_, "r")
                    bot_m = bot_cache.get(bot_dir / rel, np.bool_, "r")

                    win_toks = toks[start * WINDOW : (start + count) * WINDOW].reshape(
                        count, WINDOW
                    )
                    valid = win_toks[:, 1:] != PAD_ID
                    n_val = valid.sum(axis=1, dtype=np.int32)
                    if (n_val == 0).any():
                        raise ValueError(
                            f"{shard_path}: scored window in {rel} has 0 non-pad target tokens"
                        )

                    raw_vals = rows_2d[row_i : row_i + count] * n_val[:, None].astype(
                        np.float32
                    )
                    vals = np.zeros((count, WINDOW), dtype=np.float32)
                    vals[:, 1:] = np.where(valid, raw_vals, np.float32(0.0))
                    if not np.isfinite(vals).all():
                        raise ValueError(f"{shard_path}: non-finite scores for {b}")

                    # Quantize to bfloat16 and derive all summary metrics from the exact stored values.
                    bf16_chunk = f32_to_bf16_u16(vals)
                    q_vals = bf16_u16_to_f32(bf16_chunk)

                    top_view = top_m[start * WINDOW : (start + count) * WINDOW].reshape(
                        count, WINDOW
                    )[:, 1:]
                    bot_view = bot_m[start * WINDOW : (start + count) * WINDOW].reshape(
                        count, WINDOW
                    )[:, 1:]
                    n_top_drop = ((~top_view) & valid).sum(axis=1, dtype=np.int32)
                    n_bot_drop = ((~bot_view) & valid).sum(axis=1, dtype=np.int32)

                    w_sum = (
                        q_vals[:, 1:].sum(axis=1, dtype=np.float64).astype(np.float32)
                    )
                    w_max = np.where(valid, q_vals[:, 1:], np.float32(-np.inf)).max(
                        axis=1
                    )
                    w_min = np.where(valid, q_vals[:, 1:], np.float32(np.inf)).min(
                        axis=1
                    )
                    w_ft = (n_top_drop / n_val.astype(np.float32)).astype(np.float32)
                    w_fb = (n_bot_drop / n_val.astype(np.float32)).astype(np.float32)

                    g_first = win_lookup[(rel, start)]
                    g_slice = slice(g_first, g_first + count)
                    if seen[g_slice].any():
                        raise ValueError(f"{shard_path}: duplicate window in {rel}")
                    seen[g_slice] = True
                    n_valid_global[g_slice] = n_val
                    win_scores[g_slice] = w_sum
                    max_tok[g_slice] = w_max
                    min_tok[g_slice] = w_min
                    frac_top10[g_slice] = w_ft
                    frac_bot10[g_slice] = w_fb

                    # Write contiguous spans into output shard memmaps (splits cleanly across shard boundaries).
                    pos = 0
                    while pos < count:
                        g_cur = g_first + pos
                        sid = int(shard_ids[g_cur])
                        off = int(offsets_in_shard[g_cur])
                        take = min(count - pos, shard_bounds[sid + 1] - g_cur)
                        shard_mms[sid][off : off + take] = bf16_chunk[pos : pos + take]
                        pos += take

                    row_i += count

                for rel, w in zero_windows:
                    g_idx = win_lookup[(rel, int(w))]
                    if seen[g_idx]:
                        raise ValueError(
                            f"{shard_path}: zero_windows duplicate {(rel, w)}"
                        )
                    seen[g_idx] = True
                    n_valid_global[g_idx] = 0
                    sid = int(shard_ids[g_idx])
                    off = int(offsets_in_shard[g_idx])
                    shard_mms[sid][off] = 0

                if (shard_i + 1) % 30 == 0:
                    print(f"  [{b}] processed {shard_i + 1} shards...", flush=True)

            if not seen.all():
                raise ValueError(
                    f"Midtraining {b}: missing {int((~seen).sum())} of {n_windows} windows"
                )

            for mm in shard_mms:
                mm.flush()

            win_scores_by_b[b] = win_scores
            valid_win = n_valid_global > 0
            bucket_indices = {
                "top_doc": _topk_indices(
                    win_scores, k, largest=True, valid_mask=valid_win
                ),
                "bot_doc": _topk_indices(
                    win_scores, k, largest=False, valid_mask=valid_win
                ),
                "peak_top_tok": _topk_indices(
                    max_tok, k, largest=True, valid_mask=valid_win
                ),
                "peak_bot_tok": _topk_indices(
                    min_tok, k, largest=False, valid_mask=valid_win
                ),
                "frac_top10_tok": _topk_indices(
                    frac_top10, k, largest=True, valid_mask=valid_win
                ),
                "frac_bot10_tok": _topk_indices(
                    frac_bot10, k, largest=True, valid_mask=valid_win
                ),
            }

            ex_rows: list[dict[str, Any]] = []
            for sel in SELECTIONS:
                for rank, g_idx in enumerate(bucket_indices[sel].tolist(), start=1):
                    rel = win_paths[g_idx]
                    w = win_in_file[g_idx]
                    toks = pool_cache.get(mid_pool / rel, np.uint32, "r")
                    top_m = top_cache.get(top_dir / rel, np.bool_, "r")
                    bot_m = bot_cache.get(bot_dir / rel, np.bool_, "r")
                    s_off, e_off = w * WINDOW, (w + 1) * WINDOW
                    ids = np.array(toks[s_off:e_off], dtype=np.int32)
                    is_sc = np.zeros(WINDOW, dtype=bool)
                    is_sc[1:] = ids[1:] != PAD_ID
                    in_t = is_sc & (~np.array(top_m[s_off:e_off], dtype=bool))
                    in_b = is_sc & (~np.array(bot_m[s_off:e_off], dtype=bool))
                    sid = int(shard_ids[g_idx])
                    off = int(offsets_in_shard[g_idx])
                    t_scores = bf16_u16_to_f32(shard_mms[sid][off])
                    ex_rows.append(
                        {
                            "behavior": b,
                            "selection": sel,
                            "rank": rank,
                            "window_idx": g_idx,
                            "path": rel,
                            "label": win_labels[g_idx],
                            "window_in_file": w,
                            "doc_score": float(win_scores[g_idx]),
                            "max_token_score": float(max_tok[g_idx]),
                            "min_token_score": float(min_tok[g_idx]),
                            "frac_in_top10_mask": float(frac_top10[g_idx]),
                            "frac_in_bot10_mask": float(frac_bot10[g_idx]),
                            "n_tokens": WINDOW,
                            "n_scored_tokens": int(n_valid_global[g_idx]),
                            "text": tokenizer.decode(ids.tolist()),
                            "token_ids": ids.tolist(),
                            "tokens": _decode_pieces(ids, vocab, tokenizer),
                            "token_scores": t_scores.tolist(),
                            "is_scored": is_sc.tolist(),
                            "in_top10_mask": in_t.tolist(),
                            "in_bot10_mask": in_b.tolist(),
                        }
                    )
            _write_example_parquet(
                ex_rows, out_dir / "examples" / f"midtraining_{b}.parquet", is_sft=False
            )
        finally:
            pool_cache.close()
            top_cache.close()
            bot_cache.close()
            for mm in shard_mms:
                mmap_obj = getattr(mm, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()

    win_cols: dict[str, Any] = {
        "window_idx": np.arange(n_windows, dtype=np.int32),
        "file_idx": np.array(win_file_idx, dtype=np.int32),
        "path": win_paths,
        "label": win_labels,
        "window_in_file": np.array(win_in_file, dtype=np.int32),
        "n_valid_tokens": n_valid_global.astype(np.int32),
        "shard_id": shard_ids,
        "offset_in_shard": offsets_in_shard,
    }
    for b in behaviors:
        win_cols[f"win_score_{b}"] = win_scores_by_b[b]
    pq.write_table(
        pa.table(win_cols),
        mid_out / "windows.parquet",
        compression="zstd",
        compression_level=3,
    )
    print(f"wrote {mid_out / 'windows.parquet'} ({n_windows:,} rows)", flush=True)
    return {
        "windows": n_windows,
        "total_tokens": n_windows * WINDOW,
        "scored_tokens": int(n_valid_global.sum()),
    }


def write_readme(out_dir: Path, k: int) -> None:
    """Write the Hugging Face dataset card README.md with Parquet viewer configs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    readme = f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - data-attribution
  - influence-functions
  - ekfac
  - bergson
  - olmo-3
configs:
  - config_name: examples_sft_bold_formatting
    data_files: examples/sft_bold_formatting.parquet
  - config_name: examples_sft_both_sides
    data_files: examples/sft_both_sides.parquet
  - config_name: examples_sft_refuse_redirect
    data_files: examples/sft_refuse_redirect.parquet
  - config_name: examples_midtraining_bold_formatting
    data_files: examples/midtraining_bold_formatting.parquet
  - config_name: examples_midtraining_both_sides
    data_files: examples/midtraining_both_sides.parquet
  - config_name: examples_midtraining_refuse_redirect
    data_files: examples/midtraining_refuse_redirect.parquet
---

# EleutherAI/midspeed-scores

Token-level EK-FAC influence scores for the **midspeed** OLMo-3 7B data-filtering experiments
([EleutherAI/midspeed](https://github.com/EleutherAI/midspeed), model checkpoints in
[EleutherAI/midspeed](https://huggingface.co/EleutherAI/midspeed)).

We release scores across three target behaviors (`bold_formatting`, `both_sides`, `refuse_redirect`)
for two training pools:
- **SFT (1.00B tokens):** 392,834 examples sampled from `allenai/Dolci-Think-SFT-7B` (921.2M assistant label tokens).
- **Midtraining (9.99B tokens):** 1,219,712 windows of 8,192 tokens sampled from the OLMo-3 100B Dolmino mix (`OLMo-midtraining-mix-0625-100B.txt`, 9.92B non-pad scored target tokens).

## Contents

### 1. Full Token-Level Scores Only (no raw text redistributed)
Every stored score is the **loss-weighted per-token influence** used during filtering
(`score[t]` is the Bergson EK-FAC score for predicting token `t`, multiplied by the example/window's
valid label count so every token carries equal weight as in training, and rounded to nearest-even
**bfloat16** (`2 bytes/token`, `<u2` little-endian bit representation; `<=0.39%` relative error with
full `float32` exponent range down to `10^-38`). Non-scored positions (`t = 0`, SFT prompt tokens,
and midtraining `<|pad|>` tokens) are `0.0`. All summary scores (`doc_score_*`, `win_score_*`) and
curated Parquet `token_scores` are derived from the exact stored bfloat16 values for bit-for-bit
consistency.

- `sft/index.parquet`: maps `example_idx` -> `Dolci-Think-SFT-7B` `id`, `source`, `token_start`, `token_len`, `n_assistant_tokens`, and `doc_score_{{behavior}}` (sum of token scores).
- `sft/labels_mask.packbits.bin`: bit-packed assistant label mask (`np.unpackbits(..., bitorder="big")[:1003861610]`).
- `sft/scores/{{behavior}}.bf16.bin`: flat bfloat16 array (`1,003,861,610` tokens, `2.01 GB` per behavior).
- `midtraining/manifest.json`: pool file list and upstream `olmo-data.org` URL template.
- `midtraining/windows.parquet`: maps `window_idx` -> `path`, `label`, `window_in_file`, `n_valid_tokens`, `shard_id`, `offset_in_shard`, and `win_score_{{behavior}}` (sum of token scores).
- `midtraining/scores/{{behavior}}/shard_000.bf16.bin` ... `shard_019.bf16.bin`: 20 contiguous bfloat16 shards (`~1.0 GB` each, `19.9 GB` per behavior).

### 2. Curated Examples with Decoded Text & Full Per-Token Scores (`examples/*.parquet`)
For each dataset (`sft`, `midtraining`) and behavior (`bold_formatting`, `both_sides`, `refuse_redirect`),
we release **`{k}` examples per selection bucket** (`{k * 6:,}` rows per file) with decoded text,
decoded token pieces, per-token scores for **every token** in the document/8K window,
and the exact top-10% / bottom-10% loss-mask booleans used during training:
- `top_doc` / `bot_doc`: top-{k} and bottom-{k} documents (SFT) or 8K windows (Midtraining) by total score.
- `peak_top_tok` / `peak_bot_tok`: top-{k} and bottom-{k} documents/windows containing the highest/lowest single-token influence.
- `frac_top10_tok` / `frac_bot10_tok`: top-{k} documents/windows with the highest fraction of tokens masked by the 10% top/bottom token mask.

## Quick Start (`load_scores.py`)

Download `load_scores.py` from this repository (requires `numpy`, `pyarrow`, `huggingface_hub`, `transformers`).
It reads only the requested byte ranges over HTTP without downloading the full 66 GB archive:

```python
from datasets import load_dataset
from load_scores import load_sft_example, load_midtraining_window

# 1. Inspect curated examples directly with HF datasets
ex = load_dataset("EleutherAI/midspeed-scores", "examples_sft_bold_formatting", split="train")
print(ex[0]["selection"], ex[0]["doc_score"], list(zip(ex[0]["tokens"][:20], ex[0]["token_scores"][:20])))

# 2. Load exact token scores for any Dolci-Think-SFT-7B row in our 1B pool
dolci_row = {{"id": "...", "messages": [...]}}  # from allenai/Dolci-Think-SFT-7B
sft = load_sft_example(dolci_row, behavior="bold_formatting")

# 3. Load exact token scores for any 8,192-token midtraining window (fetches tokens from olmo-data.org)
mid = load_midtraining_window(window_idx=0, behavior="refuse_redirect")
```
"""
    (out_dir / "README.md").write_text(readme)
    shutil.copyfile(
        Path(__file__).resolve().parent / "load_scores.py", out_dir / "load_scores.py"
    )
    print(f"wrote {out_dir / 'README.md'} and {out_dir / 'load_scores.py'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export EleutherAI/midspeed-scores release files."
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Isambard $W ($SCRATCHDIR/midspeed)",
    )
    p.add_argument("--out", type=Path, required=True, help="Output staging directory")
    p.add_argument("--mode", choices=["sft", "midtraining", "all"], default="all")
    p.add_argument("--k", type=int, default=500, help="Examples per selection bucket")
    p.add_argument("--behaviors", nargs="+", choices=BEHAVIORS, default=list(BEHAVIORS))
    a = p.parse_args()

    from transformers import AutoTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    behaviors = tuple(a.behaviors)
    write_readme(a.out, a.k)

    if a.mode in ("sft", "all"):
        sft_tok = AutoTokenizer.from_pretrained(SFT_TOKENIZER)
        summary = export_sft(
            a.work_dir / "sft" / "pool",
            a.work_dir / "sft" / "scores_token_v2",
            a.work_dir / "sft" / "pools_v2",
            a.out,
            k=a.k,
            tokenizer=sft_tok,
            behaviors=behaviors,
        )
        print("SFT export summary:", summary, flush=True)

    if a.mode in ("midtraining", "all"):
        mid_tok = AutoTokenizer.from_pretrained(MID_TOKENIZER)
        summary = export_midtraining(
            a.work_dir / "pool",
            a.work_dir / "scores_v2_tok",
            a.work_dir / "masks_v2_tok",
            a.out,
            k=a.k,
            tokenizer=mid_tok,
            behaviors=behaviors,
        )
        print("Midtraining export summary:", summary, flush=True)


if __name__ == "__main__":
    main()
