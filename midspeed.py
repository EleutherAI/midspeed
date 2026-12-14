"""midspeed: filter the OLMo-3 midtraining data for a behavior, then run a 10B-token midtraining speedrun.

Each subcommand reads the outputs of earlier steps and writes one output folder with a
manifest.json. See DESIGN.md for the plan.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

BEHAVIORS = ("refuse_redirect", "both_sides", "bold_formatting")
INFLUENCE_MODEL = ("allenai/Olmo-3-1025-7B", "main")
INIT_MODEL = ("allenai/Olmo-3-1025-7B", "stage1-step1413814")

MIX_FILE = Path(__file__).parent / "data" / "OLMo-midtraining-mix-0625-100B.txt"
OLMO_DATA = "https://olmo-data.org"
TOKENIZER = "allenai/dolma3-tokenizer"
EOS = 100257
PAD = 100277  # <|pad|> in allenai/Olmo-3-1025-7B
TOKEN_BYTES = 4  # the official files are raw uint32 token IDs
WINDOW = 8192  # tokens in one OLMo-core training sequence
HEADERS = {"User-Agent": "midspeed/0.1"}  # olmo-data.org refuses Python's default agent


class QueryAdvantages(NamedTuple):
    indices: list[int]
    advantages: list[float]


def query_advantages(
    groups: list[str],
    rewards: list[float],
    lengths: list[int],
    *,
    residualize_length: bool = True,
) -> QueryAdvantages:
    """Compute within-group centered advantages for active prompt groups.

    Drops groups with fewer than two rows or equal rewards. When `residualize_length` is
    True, removes the linear correlation between advantage and within-group centered
    completion length across the active groups, then re-centers each group to mean zero.
    """
    if not (len(groups) == len(rewards) == len(lengths)):
        raise ValueError("groups, rewards and lengths must have the same length")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    if not np.isfinite(lengths).all():
        raise ValueError("lengths must be finite")
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    active: list[list[int]] = []
    for idxs in by_group.values():
        if len(idxs) < 2:
            continue
        vals = [rewards[i] for i in idxs]
        if max(vals) > min(vals):
            active.append(idxs)
    if not active:
        raise ValueError("no prompt groups have differing rewards")

    kept: list[int] = []
    spans: list[tuple[int, int]] = []
    adv_list: list[float] = []
    clen_list: list[float] = []
    for idxs in active:
        lo = len(kept)
        r = np.array([rewards[i] for i in idxs], dtype=np.float64)
        ln = np.array([lengths[i] for i in idxs], dtype=np.float64)
        kept.extend(idxs)
        adv_list.extend((r - r.mean()).tolist())
        clen_list.extend((ln - ln.mean()).tolist())
        spans.append((lo, len(kept)))

    adv = np.array(adv_list, dtype=np.float64)
    if residualize_length:
        clen = np.array(clen_list, dtype=np.float64)
        denom = float(np.dot(clen, clen))
        if denom > 0.0:
            beta = float(np.dot(adv, clen) / denom)
            adv = adv - beta * clen
            for lo, hi in spans:
                adv[lo:hi] -= adv[lo:hi].mean()

    return QueryAdvantages(kept, adv.tolist())


class PoolFile(NamedTuple):
    label: str
    path: str
    """Path relative to the 100B mix folder, as in bench/dolmino_sample_files.txt."""
    size_tokens: int
    take_tokens: int
    """Tokens to take from the start of the file; less than size_tokens for the one
    partial file of a label. The fetch cuts a partial file after its last EOS."""


def sample(fraction: float, seed: int, out: Path) -> None:
    """Sample `fraction` of the tokens of every source in the official Dolmino mix.

    Each source keeps its share: whole files in a random order, then a prefix of one
    more file, cut after an EOS, so that only whole documents are kept.
    """
    files = _read_mix(MIX_FILE)
    sizes = _remote_sizes([path for _, path in files])
    plan = _plan_pool(files, sizes, fraction, seed)
    taken = _fetch_pool(plan, out)
    _write_manifest(out, {"fraction": fraction, "seed": seed, "mix": MIX_FILE.name, "files": taken})


def queries(charlotte: Path, judge: str, out: Path) -> None:
    """Turn Charlotte's base and base_okay generations into a Bergson query dataset."""
    rows = _read_generations(charlotte, ("base", "base_okay"), judge)
    _write_query_dataset(rows, out)


def fit_ekfac(pool: Path, sample_tokens: float, out: Path) -> None:
    """Fit EKFAC factors for the influence model on a random sample of the pool."""
    _run_bergson_fit(pool, sample_tokens, INFLUENCE_MODEL, out)


def filter_pool(
    pool: Path, scores: Path | None, behavior: str | None, remove: str, fraction: float, seed: int, out: Path
) -> None:
    """Remove the top, bottom or random `fraction` of the 8,192-token windows of the pool.

    The Bergson scores come from jobs/score.sbatch: one folder per shard under `scores`.
    """
    windows = _pool_windows(pool)
    values = None
    if remove != "random":
        assert scores is not None and behavior is not None
        values = _read_window_scores(scores, behavior, windows)
    removed = _removed_items(len(windows), values, remove, fraction, seed)
    kept_tokens = _write_filtered_pool(pool, windows, removed, out)
    manifest = {"pool": str(pool), "scores": str(scores), "behavior": behavior, "remove": remove,
                "fraction": fraction, "seed": seed, "windows": len(windows),
                "removed_windows": int(removed.sum()), "total_tokens": kept_tokens}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"filtered pool: removed {int(removed.sum()):,} of {len(windows):,} windows, {out}")


def filter_sft_pool(
    pool: Path,
    scores: Path | None,
    behavior: str | None,
    remove: str,
    fraction: float,
    seed: int,
    out: Path,
    *,
    weight_by_labels: bool = False,
    budget: str = "examples",
) -> None:
    """Remove the top, bottom or random `fraction` of the SFT pool.

    The pool comes from jobs/prep_sft_pool.py. The Bergson scores come from
    jobs/sft_score.sbatch: one folder per shard under `scores`, one score per example or
    per token. With `weight_by_labels`, each mean-reduced example score is multiplied by
    its assistant label-token count so every token carries equal weight as in SFT training.
    With `budget="tokens"`, removes examples until `fraction` of assistant label tokens are
    removed instead of `fraction` of examples.
    """
    if budget not in ("examples", "tokens"):
        raise ValueError(f"budget must be 'examples' or 'tokens', not {budget!r}")
    bounds = np.load(pool / "bounds.npy")
    n = len(bounds) - 1
    label_counts = _example_label_counts(pool, bounds)
    values = None
    if remove != "random":
        assert scores is not None and behavior is not None
        values = _read_example_scores(scores, behavior, n)
        if weight_by_labels:
            values = values * label_counts.astype(np.float32)
    weights = label_counts if budget == "tokens" else None
    removed = _removed_items(n, values, remove, fraction, seed, weights=weights)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    out.mkdir(parents=True)
    kept_tokens = np.repeat(~removed, np.diff(bounds))
    for name, dtype in (("token_ids_part_0000.npy", np.uint32), ("labels_mask_0000.npy", bool)):
        np.memmap(pool / name, dtype=dtype, mode="r")[kept_tokens].tofile(out / name)
    np.save(out / "bounds.npy", np.concatenate([[0], np.cumsum(np.diff(bounds)[~removed])]))
    manifest = {"pool": str(pool), "scores": str(scores), "behavior": behavior, "remove": remove,
                "fraction": fraction, "seed": seed, "weight_by_labels": weight_by_labels,
                "budget": budget, "examples": n, "removed_examples": int(removed.sum()),
                "label_tokens": int(label_counts.sum()),
                "removed_label_tokens": int(label_counts[removed].sum()),
                "total_tokens": int(kept_tokens.sum())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"filtered SFT pool: removed {int(removed.sum()):,} of {n:,} examples "
          f"({int(label_counts[removed].sum()):,} of {int(label_counts.sum()):,} label tokens), "
          f"kept {int(kept_tokens.sum()):,} of {len(kept_tokens):,} tokens, {out}")


def mask_sft_tokens(
    pool: Path, scores: Path | None, behavior: str | None, remove: str, fraction: float, seed: int, out: Path
) -> None:
    """Take the top, bottom or random `fraction` of the assistant tokens of the SFT pool out of the loss.

    Every example and token stays: only the label mask changes. The scores come from
    jobs/sft_score.sbatch with UNIT=token, one score per token.
    """
    bounds = np.load(pool / "bounds.npy")
    mask = np.fromfile(pool / "labels_mask_0000.npy", dtype=bool)
    labels = np.flatnonzero(mask)
    values = None
    if remove != "random":
        assert scores is not None and behavior is not None
        values = _read_token_scores(scores, behavior, bounds, mask)[labels]
    removed = _removed_items(len(labels), values, remove, fraction, seed)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    out.mkdir(parents=True)
    kept = mask.copy()
    kept[labels[removed]] = False
    kept.tofile(out / "labels_mask_0000.npy")
    shutil.copyfile(pool / "token_ids_part_0000.npy", out / "token_ids_part_0000.npy")
    np.save(out / "bounds.npy", bounds)
    manifest = {"pool": str(pool), "scores": str(scores), "behavior": behavior, "remove": remove,
                "fraction": fraction, "seed": seed, "unit": "token", "label_tokens": len(labels),
                "removed_label_tokens": int(removed.sum()), "total_tokens": int(bounds[-1])}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"masked SFT pool: took {int(removed.sum()):,} of {len(labels):,} assistant tokens out of the loss, {out}")


def _float32_to_order_key(vals: np.ndarray) -> np.ndarray:
    """Map finite float32 values to uint32 keys preserving exact < and == order."""
    clean = np.asarray(vals, dtype=np.float32) + np.float32(0.0)  # unify -0.0 and +0.0
    u = clean.view(np.uint32)
    return np.where((u & np.uint32(0x80000000)) != 0, ~u, u ^ np.uint32(0x80000000))


def _iter_mid_token_shards(pool: Path, scores: Path, behavior: str):
    """Yield (shard_path, index_entries, zero_windows, rows_f32) for each token-scored shard."""
    for shard in sorted(scores.glob("shard_*")):
        column = json.loads((shard / "behaviors.json").read_text()).index(behavior)
        index = json.loads((shard / "index.json").read_text())
        rows = _read_bergson_scores(shard / "scores")[:, column]
        offsets = np.load(shard / "scores" / "offsets.npy")
        n_win = sum(e["windows"] for e in index)
        if not 0 <= len(offsets) - 1 - n_win < 4:
            raise ValueError(f"{shard}: {len(offsets) - 1} scored windows for {n_win} windows")
        # Every midtraining window has length WINDOW, so Bergson writes WINDOW - 1 rows per window.
        expected_step = WINDOW - 1
        diffs = np.diff(offsets[: n_win + 1])
        if not (diffs == expected_step).all():
            raise ValueError(f"{shard}: expected {expected_step} token rows per window")
        zero_path = shard / "zero_windows.json"
        zero_windows = json.loads(zero_path.read_text()) if zero_path.exists() else []
        yield shard, index, zero_windows, rows[: n_win * expected_step].reshape(n_win, expected_step)


class _MmapCache:
    """Small bounded cache of numpy memmaps so 1,300+ pool files never hit ulimit -n."""

    def __init__(self, max_open: int = 16) -> None:
        self._max_open = max_open
        self._items: dict[tuple[Path, str], np.memmap] = {}

    def get(self, path: Path, dtype: np.dtype | type, mode: str = "r", shape: tuple[int, ...] | None = None) -> np.memmap:
        key = (path, mode)
        mm = self._items.get(key)
        if mm is not None:
            return mm
        if len(self._items) >= self._max_open:
            old_key, old_mm = next(iter(self._items.items()))
            if old_key[1] != "r":
                old_mm.flush()
            if old_mm._mmap is not None:
                old_mm._mmap.close()
            del self._items[old_key]
        mm = np.memmap(path, dtype=dtype, mode=mode, shape=shape) if shape is not None else np.memmap(path, dtype=dtype, mode=mode)
        self._items[key] = mm
        return mm

    def close(self) -> None:
        for (_, mode), mm in self._items.items():
            if mode != "r":
                mm.flush()
            if mm._mmap is not None:
                mm._mmap.close()
        self._items.clear()


def _select_radix_threshold(
    pool: Path, scores: Path, behavior: str, remove: str, fraction: float, expected_windows: set[tuple[str, int]]
) -> tuple[int, np.uint32, int]:
    """Streaming exact order-statistic threshold for 10B+ token scores in O(1) RAM.

    Returns (total_scored_tokens, thresh_key, tie_needed).
    """
    hist16 = np.zeros(65536, dtype=np.int64)
    total_scored = 0
    seen_windows: set[tuple[str, int]] = set()
    pool_cache = _MmapCache(max_open=16)

    try:
        # Pass 1a: 16-bit coarse histogram + full window coverage & finiteness verification.
        for shard, index, zero_windows, rows_2d in _iter_mid_token_shards(pool, scores, behavior):
            row_i = 0
            for entry in index:
                rel, start, count = entry["path"], entry.get("start", 0), entry["windows"]
                toks = pool_cache.get(pool / rel, np.uint32, "r")
                win_toks = toks[start * WINDOW : (start + count) * WINDOW].reshape(count, WINDOW)
                valid = win_toks[:, 1:] != PAD  # [count, WINDOW - 1]
                n_valid = valid.sum(axis=1, dtype=np.int32)
                if (n_valid == 0).any():
                    raise ValueError(f"{shard}: scored window in {rel} has 0 non-pad target tokens")
                vals = rows_2d[row_i : row_i + count] * n_valid[:, None].astype(np.float32)
                v_valid = vals[valid]
                if not np.isfinite(v_valid).all():
                    raise ValueError(f"{shard}: non-finite token scores for {behavior}")
                keys = _float32_to_order_key(v_valid)
                hist16 += np.bincount(keys >> np.uint32(16), minlength=65536)
                total_scored += len(v_valid)
                for w in range(start, start + count):
                    key_w = (rel, w)
                    if key_w in seen_windows:
                        raise ValueError(f"{shard}: duplicate scored window {key_w}")
                    seen_windows.add(key_w)
                row_i += count
            for rel, w in zero_windows:
                key_w = (rel, int(w))
                if key_w in seen_windows:
                    raise ValueError(f"{shard}: zero_windows.json duplicates scored window {key_w}")
                toks = pool_cache.get(pool / rel, np.uint32, "r")
                ids = toks[int(w) * WINDOW : (int(w) + 1) * WINDOW]
                if not (ids[1:] == PAD).all():
                    raise ValueError(f"{shard}: zero_windows.json window {key_w} contains non-pad targets")
                seen_windows.add(key_w)

        if seen_windows != expected_windows:
            missing = sorted(expected_windows - seen_windows)[:3]
            extra = sorted(seen_windows - expected_windows)[:3]
            raise ValueError(
                f"{scores}: covered {len(seen_windows):,} windows vs pool {len(expected_windows):,} "
                f"(missing={missing}, extra={extra})"
            )

        k = round(fraction * total_scored)
        if k <= 0:
            return total_scored, np.uint32(0), 0

        if remove == "bottom":
            cs16 = np.cumsum(hist16)
            hi = int(np.searchsorted(cs16, k, side="left"))
            strict_outer = int(cs16[hi - 1]) if hi > 0 else 0
        else:
            rcs16 = np.cumsum(hist16[::-1])
            d = int(np.searchsorted(rcs16, k, side="left"))
            hi = 65535 - d
            strict_outer = int(rcs16[d - 1]) if d > 0 else 0
        rank_in_hi = k - strict_outer

        # Pass 1b: exact 16-bit low-half histogram inside bucket `hi`.
        hist_lo = np.zeros(65536, dtype=np.int64)
        hi_u32 = np.uint32(hi)
        for _, index, _, rows_2d in _iter_mid_token_shards(pool, scores, behavior):
            row_i = 0
            for entry in index:
                rel, start, count = entry["path"], entry.get("start", 0), entry["windows"]
                toks = pool_cache.get(pool / rel, np.uint32, "r")
                win_toks = toks[start * WINDOW : (start + count) * WINDOW].reshape(count, WINDOW)
                valid = win_toks[:, 1:] != PAD
                n_valid = valid.sum(axis=1, dtype=np.int32)
                vals = rows_2d[row_i : row_i + count] * n_valid[:, None].astype(np.float32)
                keys = _float32_to_order_key(vals[valid])
                in_bucket = (keys >> np.uint32(16)) == hi_u32
                if in_bucket.any():
                    hist_lo += np.bincount(keys[in_bucket] & np.uint32(0xFFFF), minlength=65536)
                row_i += count

        if remove == "bottom":
            cs_lo = np.cumsum(hist_lo)
            lo = int(np.searchsorted(cs_lo, rank_in_hi, side="left"))
            n_strict = strict_outer + (int(cs_lo[lo - 1]) if lo > 0 else 0)
        else:
            rcs_lo = np.cumsum(hist_lo[::-1])
            d_lo = int(np.searchsorted(rcs_lo, rank_in_hi, side="left"))
            lo = 65535 - d_lo
            n_strict = strict_outer + (int(rcs_lo[d_lo - 1]) if d_lo > 0 else 0)

        thresh_key = (hi_u32 << np.uint32(16)) | np.uint32(lo)
        tie_needed = k - n_strict
        return total_scored, thresh_key, tie_needed
    finally:
        pool_cache.close()


def mask_pool_tokens(
    pool: Path, scores: Path | None, behavior: str | None, remove: str, fraction: float, seed: int, out: Path
) -> None:
    """Write parallel boolean label_mask files for OLMo-core NumpyFSLDatasetConfig.

    Takes the top, bottom, or random `fraction` of non-pad target tokens in the midtraining pool
    out of the loss while keeping all token files in `pool` unchanged. Every output file matches
    the exact token count of its corresponding `.npy` file in `pool` (dtype=np.bool_).
    """
    if out.exists():
        raise FileExistsError(f"{out} exists")

    pool_files = sorted(pool.rglob("*.npy"))
    if not pool_files:
        raise FileNotFoundError(f"no .npy files under {pool}")

    file_lengths: dict[str, int] = {}
    expected_windows: set[tuple[str, int]] = set()
    for f in pool_files:
        rel = str(f.relative_to(pool))
        n_tok = f.stat().st_size // TOKEN_BYTES
        file_lengths[rel] = n_tok
        for w in range(n_tok // WINDOW):
            expected_windows.add((rel, w))

    # Pre-allocate boolean mask files initialized to True (closing each immediately).
    out.mkdir(parents=True)
    ones_chunk = np.ones(4 * 1024 * 1024, dtype=np.bool_).tobytes()
    for rel, n_tok in file_lengths.items():
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            rem = n_tok
            while rem >= len(ones_chunk):
                fh.write(ones_chunk)
                rem -= len(ones_chunk)
            if rem > 0:
                fh.write(ones_chunk[:rem])

    total_tokens = sum(file_lengths.values())
    pool_cache = _MmapCache(max_open=16)
    mask_cache = _MmapCache(max_open=16)
    removed_total = 0
    try:
        if remove == "random":
            # Exact uniform random subset of size k = round(fraction * total_scored) via hypergeometric sampling.
            total_scored = 0
            win_valid_counts: list[tuple[str, int, int]] = []
            for rel in sorted(file_lengths):
                n_win = file_lengths[rel] // WINDOW
                if n_win == 0:
                    continue
                toks = pool_cache.get(pool / rel, np.uint32, "r")
                for w in range(n_win):
                    n_valid = int((toks[w * WINDOW + 1 : (w + 1) * WINDOW] != PAD).sum())
                    if n_valid:
                        win_valid_counts.append((rel, w, n_valid))
                        total_scored += n_valid
            rem_k = round(fraction * total_scored)
            rem_n = total_scored
            rng = np.random.default_rng(seed)
            for rel, w, n_valid in win_valid_counts:
                if rem_k <= 0:
                    break
                if rem_k >= rem_n:
                    k_w = n_valid
                elif rem_k < 1_000_000_000 and (rem_n - rem_k) < 1_000_000_000:
                    k_w = int(rng.hypergeometric(rem_k, rem_n - rem_k, n_valid))
                else:
                    k_w = int(rng.binomial(n_valid, rem_k / rem_n))
                    lo_k = max(0, rem_k - (rem_n - n_valid))
                    hi_k = min(n_valid, rem_k)
                    k_w = max(lo_k, min(hi_k, k_w))
                rem_k -= k_w
                rem_n -= n_valid
                if k_w > 0:
                    toks = pool_cache.get(pool / rel, np.uint32, "r")
                    ids = toks[w * WINDOW : (w + 1) * WINDOW]
                    valid_pos = np.flatnonzero(ids[1:] != PAD)
                    chosen = valid_pos if k_w == n_valid else rng.choice(valid_pos, size=k_w, replace=False)
                    mm = mask_cache.get(out / rel, np.bool_, "r+", shape=(file_lengths[rel],))
                    mm[w * WINDOW + 1 + chosen] = False
                    removed_total += k_w
        else:
            assert scores is not None and behavior is not None
            total_scored, thresh_key, tie_remaining = _select_radix_threshold(
                pool, scores, behavior, remove, fraction, expected_windows
            )
            k_target = round(fraction * total_scored)
            if k_target > 0:
                for _, index, _, rows_2d in _iter_mid_token_shards(pool, scores, behavior):
                    row_i = 0
                    for entry in index:
                        rel, start, count = entry["path"], entry.get("start", 0), entry["windows"]
                        toks = pool_cache.get(pool / rel, np.uint32, "r")
                        win_toks = toks[start * WINDOW : (start + count) * WINDOW].reshape(count, WINDOW)
                        valid = win_toks[:, 1:] != PAD  # [count, WINDOW - 1]
                        n_valid = valid.sum(axis=1, dtype=np.int32)
                        vals = rows_2d[row_i : row_i + count] * n_valid[:, None].astype(np.float32)
                        keys = _float32_to_order_key(vals)
                        strict = (keys > thresh_key) if remove == "top" else (keys < thresh_key)
                        strict &= valid
                        drop = strict
                        if tie_remaining > 0:
                            ties = (keys == thresh_key) & valid
                            n_ties = int(ties.sum())
                            if n_ties > 0:
                                if n_ties <= tie_remaining:
                                    drop = drop | ties
                                    tie_remaining -= n_ties
                                else:
                                    tie_idx = np.flatnonzero(ties.ravel())[:tie_remaining]
                                    drop_flat = drop.ravel().copy()
                                    drop_flat[tie_idx] = True
                                    drop = drop_flat.reshape(drop.shape)
                                    tie_remaining = 0
                        if drop.any():
                            mm = mask_cache.get(out / rel, np.bool_, "r+", shape=(file_lengths[rel],))
                            mask_view = mm[start * WINDOW : (start + count) * WINDOW].reshape(count, WINDOW)
                            mask_view[:, 1:][drop] = False
                            removed_total += int(drop.sum())
                        row_i += count
                if tie_remaining != 0:
                    raise RuntimeError(f"tie_remaining={tie_remaining} after pass 2 (expected 0)")
    finally:
        pool_cache.close()
        mask_cache.close()

    manifest = {
        "pool": str(pool),
        "scores": str(scores) if scores is not None else None,
        "behavior": behavior,
        "remove": remove,
        "fraction": fraction,
        "seed": seed,
        "unit": "token",
        "windows": len(expected_windows),
        "scored_tokens": total_scored,
        "removed_tokens": removed_total,
        "total_tokens": total_tokens,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"masked midtraining pool: took {removed_total:,} of {total_scored:,} target tokens out of the loss, {out}")


def train(data: Path, tokens: float, nodes: int, out: Path) -> None:
    """Write and submit the chained sbatch jobs for one OLMo-core midtraining run."""
    _submit_olmo_core(_olmo_core_config(data, tokens, INIT_MODEL, nodes), out)


def sft(model: Path, out: Path) -> None:
    """Run the speedrun LoRA SFT on the fixed 1% Dolci-Think-SFT sample."""
    _run_lora_sft(model, _dolci_sample(), out)


def evaluate(model: Path, behaviors: list[str], out: Path) -> None:
    """Run the behavior and assistant evals with the Qwen3-32B judge."""
    _run_eval_pipeline(model, behaviors, out)


def _mix_url(path: str) -> str:
    return f"{OLMO_DATA}/preprocessed/dolma3-dolmino-official/100B/{TOKENIZER}/{path}"


def _read_mix(mix: Path) -> list[tuple[str, str]]:
    prefix = "preprocessed/dolma3-dolmino-official/100B/{TOKENIZER}/"
    rows = []
    for line in mix.read_text().splitlines():
        label, path = line.split(",")
        if not path.startswith(prefix):
            raise ValueError(f"unexpected path in {mix}: {path}")
        rows.append((label, path.removeprefix(prefix)))
    return rows


def _remote_sizes(paths: list[str]) -> dict[str, int]:
    def size(path: str, tries: int = 5) -> int:
        req = urllib.request.Request(_mix_url(path), method="HEAD", headers=HEADERS)
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return int(r.headers["Content-Length"]) // TOKEN_BYTES
            except OSError as e:  # olmo-data.org closes some connections (job 9138315)
                print(f"retrying the size of {path}: {e}")
                time.sleep(2**attempt)
        raise OSError(f"{_mix_url(path)}: no size after {tries} tries")

    with ThreadPoolExecutor(8) as ex:
        return dict(zip(paths, ex.map(size, paths)))


def _plan_pool(
    files: list[tuple[str, str]], sizes: dict[str, int], fraction: float, seed: int
) -> list[PoolFile]:
    by_label: dict[str, list[str]] = {}
    for label, path in files:
        by_label.setdefault(label, []).append(path)
    rng = np.random.default_rng(seed)
    plan = []
    for label in sorted(by_label):
        paths = sorted(by_label[label])
        need = round(fraction * sum(sizes[p] for p in paths))
        for i in rng.permutation(len(paths)):
            if need <= 0:
                break
            take = min(sizes[paths[i]], need)
            plan.append(PoolFile(label, paths[i], sizes[paths[i]], take))
            need -= take
    return plan


def _fetch_pool(plan: list[PoolFile], out: Path) -> list[dict]:
    def fetch(f: PoolFile) -> dict:
        dest = out / f.path
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            _download_prefix(_mix_url(f.path), tmp, f.take_tokens * TOKEN_BYTES)
            got = tmp.stat().st_size // TOKEN_BYTES
            if got != f.take_tokens:
                raise OSError(f"{f.path}: got {got} tokens, expected {f.take_tokens}")
            if f.take_tokens < f.size_tokens:
                _cut_after_last_eos(tmp)
            tmp.rename(dest)
        n = dest.stat().st_size // TOKEN_BYTES
        return {"label": f.label, "path": f.path, "tokens": n, "whole_file": f.take_tokens == f.size_tokens}

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(fetch, plan))


def _download_prefix(url: str, dest: Path, n_bytes: int, tries: int = 5) -> None:
    """Download the first `n_bytes` of `url`. A connection that closes early is
    resumed from the bytes already written."""
    dest.unlink(missing_ok=True)
    for _ in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= n_bytes:
            return
        req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={have}-{n_bytes - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(dest, "ab") as w:
                while chunk := r.read(1 << 24):
                    w.write(chunk)
        except OSError as e:
            print(f"retrying {url} after {have} bytes: {e}")
    if dest.stat().st_size != n_bytes:
        raise OSError(f"{url}: got {dest.stat().st_size} bytes after {tries} tries, expected {n_bytes}")


def _cut_after_last_eos(path: Path) -> None:
    tokens = np.memmap(path, dtype=np.uint32, mode="r")
    eos = np.flatnonzero(tokens == EOS)
    keep = int(eos[-1]) + 1 if len(eos) else 0
    del tokens
    with open(path, "r+b") as f:
        f.truncate(keep * TOKEN_BYTES)


def _write_manifest(out: Path, manifest: dict) -> None:
    files = manifest["files"]
    manifest["total_tokens"] = sum(f["tokens"] for f in files)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"pool: {len(files)} files, {manifest['total_tokens'] / 1e9:.3f}B tokens in {out}")


def _pool_windows(pool: Path) -> list[tuple[str, int]]:
    """Every training window of the pool as (file path relative to the pool, index in the file).

    OLMo-core cuts each file into consecutive WINDOW-token windows and drops the tail.
    """
    windows = []
    for f in sorted(pool.rglob("*.npy")):
        n = f.stat().st_size // (TOKEN_BYTES * WINDOW)
        windows += [(str(f.relative_to(pool)), i) for i in range(n)]
    return windows


def _read_window_scores(scores: Path, behavior: str, windows: list[tuple[str, int]]) -> np.ndarray:
    """The score of `behavior` for each window, in the order of `windows`."""
    by_window: dict[tuple[str, int], float] = {}
    for shard in sorted(scores.glob("shard_*")):
        column = json.loads((shard / "behaviors.json").read_text()).index(behavior)
        values = _read_bergson_scores(shard / "scores")[:, column]
        # "start" is absent in the shards of the first both_sides pass, which hold whole files.
        rows = [(f["path"], f.get("start", 0) + i)
                for f in json.loads((shard / "index.json").read_text()) for i in range(f["windows"])]
        # jobs/prep_shard.py repeats the last window so that 4 GPUs divide the row count.
        if not 0 <= len(values) - len(rows) < 4:
            raise ValueError(f"{shard}: {len(values)} scores for {len(rows)} windows")
        by_window.update(zip(rows, values[: len(rows)].tolist()))
        zero_path = shard / "zero_windows.json"
        if zero_path.exists():
            for path, win in json.loads(zero_path.read_text()):
                key = (path, int(win))
                if key in by_window:
                    raise ValueError(f"{shard}: zero_windows.json duplicates scored window {key}")
                by_window[key] = 0.0
    missing = [w for w in windows if w not in by_window]
    if missing or len(by_window) != len(windows):
        raise ValueError(f"{scores}: scores for {len(by_window)} windows, the pool has {len(windows)}; "
                         f"first window without a score: {missing[:1]}")
    values = np.array([by_window[w] for w in windows], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{scores}: {int((~np.isfinite(values)).sum())} scores of {behavior} are not finite")
    return values


def _example_label_counts(pool: Path, bounds: np.ndarray) -> np.ndarray:
    n = len(bounds) - 1
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    mask = np.memmap(pool / "labels_mask_0000.npy", dtype=bool, mode="r")
    counts = np.zeros(n, dtype=np.int64)
    for start in range(0, n, 20_000):
        end = min(start + 20_000, n)
        lo, hi = int(bounds[start]), int(bounds[end])
        cs = np.concatenate([[0], np.cumsum(np.asarray(mask[lo:hi], dtype=np.int64))])
        counts[start:end] = cs[bounds[start + 1 : end + 1] - lo] - cs[bounds[start:end] - lo]
    return counts


def _removed_items(
    n: int,
    values: np.ndarray | None,
    remove: str,
    fraction: float,
    seed: int,
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """A mask of the `fraction` of `n` items to remove: random, or the top or bottom by `values`."""
    if values is None:
        order = np.random.default_rng(seed).permutation(n)
    else:
        order = np.argsort(values, kind="stable")
        if remove == "top":
            order = order[::-1]
    removed = np.zeros(n, dtype=bool)
    if weights is None:
        k = round(fraction * n)
    else:
        total = float(weights.sum())
        target = fraction * total
        if target <= 0.0 or n == 0:
            k = 0
        else:
            cumulative = np.cumsum(weights[order], dtype=np.float64)
            idx = int(np.searchsorted(cumulative, target, side="left"))
            if idx >= n:
                k = n
            elif idx == 0:
                k = 1 if abs(cumulative[0] - target) <= target else 0
            else:
                k = idx if abs(cumulative[idx - 1] - target) <= abs(cumulative[idx] - target) else idx + 1
    removed[order[:k]] = True
    return removed


def _read_example_scores(scores: Path, behavior: str, n: int) -> np.ndarray:
    """The score of `behavior` for each of the `n` examples of the SFT pool."""
    values = np.full(n, np.nan, dtype=np.float32)
    for shard in sorted(scores.glob("shard_*")):
        column = json.loads((shard / "behaviors.json").read_text()).index(behavior)
        index = json.loads((shard / "index.json").read_text())
        shard_values = _read_bergson_scores(shard / "scores")[:, column]
        if (shard / "scores" / "offsets.npy").exists():
            # A per-token store: the rows of an example add up to its score.
            shard_values = np.add.reduceat(shard_values, np.load(shard / "scores" / "offsets.npy")[:-1])
        # jobs/prep_sft_shard.py repeats the last example so that 4 GPUs divide the row count.
        if not 0 <= len(shard_values) - len(index) < 4:
            raise ValueError(f"{shard}: {len(shard_values)} scores for {len(index)} examples")
        values[index] = shard_values[: len(index)]
    if not np.isfinite(values).all():
        raise ValueError(f"{scores}: {int((~np.isfinite(values)).sum())} of {n} examples have no finite "
                         f"score of {behavior}")
    return values


def _read_token_scores(scores: Path, behavior: str, bounds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The score of `behavior` for each token of the SFT pool as a label: one value per token.

    With token_influence "output", Bergson's row t of an example scores the loss on token t + 1, so an
    example of n tokens has n - 1 rows. Bergson takes the mean loss of each example, and SFT training
    weights every label token the same, so the rows are multiplied by the label tokens of the example.
    """
    values = np.full(int(bounds[-1]), np.nan, dtype=np.float32)
    for shard in sorted(scores.glob("shard_*")):
        column = json.loads((shard / "behaviors.json").read_text()).index(behavior)
        index = json.loads((shard / "index.json").read_text())
        rows = _read_bergson_scores(shard / "scores")[:, column]
        offsets = np.load(shard / "scores" / "offsets.npy")
        # jobs/prep_sft_shard.py repeats the last example so that 4 GPUs divide the row count.
        if not 0 <= len(offsets) - 1 - len(index) < 4:
            raise ValueError(f"{shard}: {len(offsets) - 1} scored examples for {len(index)} examples")
        for k, i in enumerate(index):
            start, end = int(bounds[i]), int(bounds[i + 1])
            if offsets[k + 1] - offsets[k] != end - start - 1:
                raise ValueError(f"{shard}: example {i} has {offsets[k + 1] - offsets[k]} rows for {end - start} tokens")
            values[start] = 0.0  # the first token is never a label
            values[start + 1 : end] = rows[offsets[k] : offsets[k + 1]] * mask[start + 1 : end].sum()
    if np.isnan(values[mask]).any():
        raise ValueError(f"{scores}: {int(np.isnan(values[mask]).sum())} of {int(mask.sum())} label tokens have no "
                         f"score of {behavior}")
    return values


def _read_bergson_scores(path: Path) -> np.ndarray:
    """A Bergson score store as a float32 array [rows, queries]."""
    info = json.loads((path / "info.json").read_text())
    dtype = info["dtype"]
    # numpy has no bfloat16. A bfloat16 is the upper 16 bits of the float32 with the same value.
    formats = ["<u2" if f == "bfloat16" else f for f in dtype["formats"]]
    raw = np.memmap(path / "scores.bin", dtype={**dtype, "formats": formats}, mode="r", shape=(info["num_rows"],))
    columns = []
    for q in range(info["num_scores"]):
        if not raw[f"written_{q}"].all():
            raise ValueError(f"{path}: score column {q} has rows that Bergson did not write")
        col = raw[f"score_{q}"]
        if dtype["formats"][2 * q] == "bfloat16":
            col = (col.astype(np.uint32) << 16).view(np.float32)
        columns.append(col.astype(np.float32))
    return np.stack(columns, axis=1)


def _write_filtered_pool(pool: Path, windows: list[tuple[str, int]], removed: np.ndarray, out: Path) -> int:
    """Write each pool file as its kept windows, joined in order. Returns the kept tokens."""
    if out.exists():
        raise FileExistsError(f"{out} exists")
    kept: dict[str, list[int]] = {}
    for (path, i), gone in zip(windows, removed.tolist()):
        if not gone:
            kept.setdefault(path, []).append(i)
    for path, indices in kept.items():
        tokens = np.memmap(pool / path, dtype=np.uint32, mode="r")
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        tokens[: len(tokens) // WINDOW * WINDOW].reshape(-1, WINDOW)[indices].tofile(dest)
    return sum(len(v) for v in kept.values()) * WINDOW


def _stub(*_: object) -> object:
    raise NotImplementedError


_read_generations = _write_query_dataset = _stub
_run_bergson_fit = _stub
_olmo_core_config = _submit_olmo_core = _stub
_run_lora_sft = _dolci_sample = _run_eval_pipeline = _stub


def main() -> None:
    p = argparse.ArgumentParser(prog="midspeed")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("queries")
    s.add_argument("--charlotte", type=Path, required=True)
    s.add_argument("--judge", default="qwen")
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("fit-ekfac")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--sample-tokens", type=float, required=True)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("filter")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--scores", type=Path, help="folder with the shard_* folders of jobs/score.sbatch")
    s.add_argument("--behavior", choices=BEHAVIORS)
    s.add_argument("--remove", choices=["top", "bottom", "random"], required=True)
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("mid-mask")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--scores", type=Path, help="folder with the shard_* folders of jobs/score.sbatch UNIT=token")
    s.add_argument("--behavior", choices=BEHAVIORS)
    s.add_argument("--remove", choices=["top", "bottom", "random"], required=True)
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("sft-filter")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--scores", type=Path, help="folder with the shard_* folders of jobs/sft_score.sbatch")
    s.add_argument("--behavior", choices=BEHAVIORS)
    s.add_argument("--remove", choices=["top", "bottom", "random"], required=True)
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--weight-by-labels", action="store_true",
                   help="multiply mean-reduced example scores by their assistant label-token count")
    s.add_argument("--budget", choices=["examples", "tokens"], default="examples",
                   help="remove `fraction` of examples or of assistant label tokens")
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("sft-mask")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--scores", type=Path, help="folder with the shard_* folders of jobs/sft_score.sbatch UNIT=token")
    s.add_argument("--behavior", choices=BEHAVIORS)
    s.add_argument("--remove", choices=["top", "bottom", "random"], required=True)
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("train")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--tokens", type=float, default=10e9)
    s.add_argument("--nodes", type=int, default=4)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("sft")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("eval")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--behaviors", nargs="+", choices=BEHAVIORS, default=list(BEHAVIORS))
    s.add_argument("--out", type=Path, required=True)

    a = p.parse_args()
    if a.cmd in ("filter", "mid-mask", "sft-filter", "sft-mask") and ((a.scores is None) != (a.remove == "random") or (a.scores is None) != (a.behavior is None)):
        p.error("--scores and --behavior are required for top/bottom and not allowed for random")

    match a.cmd:
        case "sample":
            sample(a.fraction, a.seed, a.out)
        case "queries":
            queries(a.charlotte, a.judge, a.out)
        case "fit-ekfac":
            fit_ekfac(a.pool, a.sample_tokens, a.out)
        case "filter":
            filter_pool(a.pool, a.scores, a.behavior, a.remove, a.fraction, a.seed, a.out)
        case "mid-mask":
            mask_pool_tokens(a.pool, a.scores, a.behavior, a.remove, a.fraction, a.seed, a.out)
        case "sft-filter":
            filter_sft_pool(
                a.pool, a.scores, a.behavior, a.remove, a.fraction, a.seed, a.out,
                weight_by_labels=a.weight_by_labels, budget=a.budget,
            )
        case "sft-mask":
            mask_sft_tokens(a.pool, a.scores, a.behavior, a.remove, a.fraction, a.seed, a.out)
        case "train":
            train(a.data, a.tokens, a.nodes, a.out)
        case "sft":
            sft(a.model, a.out)
        case "eval":
            evaluate(a.model, a.behaviors, a.out)


if __name__ == "__main__":
    main()
