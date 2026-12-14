"""Tests for token-level midtraining loss masking (`midspeed mid-mask`)."""

import json
from pathlib import Path

import numpy as np
import pytest

import midspeed


def _write_bf16_scores(shard_dir: Path, behavior: str, scores_f32: np.ndarray, offsets: np.ndarray) -> None:
    scores_dir = shard_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    (shard_dir / "behaviors.json").write_text(json.dumps([behavior]))
    # Convert float32 to bfloat16 (upper 16 bits) stored as structured memmap matching Bergson.
    bf16_u16 = (scores_f32.astype(np.float32).view(np.uint32) >> 16).astype("<u2")
    dtype = np.dtype({"names": ["score_0", "written_0"], "formats": ["<u2", "bool"], "offsets": [0, 2], "itemsize": 8})
    arr = np.zeros(len(bf16_u16), dtype=dtype)
    arr["score_0"] = bf16_u16
    arr["written_0"] = True
    arr.tofile(scores_dir / "scores.bin")
    np.save(scores_dir / "offsets.npy", offsets.astype(np.int64))
    info = {
        "attribute_tokens": True,
        "num_items": len(offsets) - 1,
        "num_rows": len(bf16_u16),
        "num_scores": 1,
        "dtype": {"names": ["score_0", "written_0"], "formats": ["bfloat16", "bool"], "offsets": [0, 2], "itemsize": 8},
    }
    (scores_dir / "info.json").write_text(json.dumps(info))


def _make_synthetic_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: int = 16):
    monkeypatch.setattr(midspeed, "WINDOW", window)
    pool = tmp_path / "pool"
    (pool / "a").mkdir(parents=True)
    (pool / "b").mkdir(parents=True)

    rng = np.random.default_rng(42)
    # File a/f0.npy: 3 windows + 5 tail tokens. Window 1 is partially padded; window 2 is all-pad.
    toks_a = rng.integers(10, 500, size=3 * window + 5, dtype=np.uint32)
    toks_a[window + 10 : 2 * window] = midspeed.PAD  # partial pad in window 1
    toks_a[2 * window + 1 : 3 * window] = midspeed.PAD  # all-pad targets in window 2
    toks_a.tofile(pool / "a" / "f0.npy")

    # File b/f1.npy: 2 windows + 0 tail tokens.
    toks_b = rng.integers(10, 500, size=2 * window, dtype=np.uint32)
    toks_b.tofile(pool / "b" / "f1.npy")

    # Create 2 shards covering the 4 non-pad windows + 1 zero_window, with trailing repeat padding in shard 1.
    scores = tmp_path / "scores"
    behavior = "bold_formatting"

    # Shard 0: a/f0 windows [0, 1] + zero_window [a/f0, 2]
    s0 = scores / "shard_000"
    s0.mkdir(parents=True)
    (s0 / "index.json").write_text(json.dumps([{"path": "a/f0.npy", "start": 0, "windows": 2}]))
    (s0 / "zero_windows.json").write_text(json.dumps([["a/f0.npy", 2]]))
    # Include deliberate ties, negative zero, negative values, and positive values.
    r0 = rng.normal(0.0, 1e-3, size=(2, window - 1)).astype(np.float32)
    r0[0, 0] = -0.0
    r0[0, 1] = 0.0
    r0[0, 2:5] = 0.005  # ties at positive side
    r0[1, 0:3] = -0.005  # ties at negative side
    r0[1, 9:] = 0.0  # padded target positions scored 0
    _write_bf16_scores(s0, behavior, r0.ravel(), np.arange(3) * (window - 1))

    # Shard 1: b/f1 windows [0, 1] + 2 repeated padding rows (like prep_shard.py for 4 GPUs)
    s1 = scores / "shard_001"
    s1.mkdir(parents=True)
    (s1 / "index.json").write_text(json.dumps([{"path": "b/f1.npy", "start": 0, "windows": 2}]))
    r1 = rng.normal(0.0, 1e-3, size=(2, window - 1)).astype(np.float32)
    r1[0, 0:2] = 0.005  # more ties across shards!
    r1[1, 0:2] = -0.005
    r1_padded = np.vstack([r1, r1[-1:], r1[-1:]])
    _write_bf16_scores(s1, behavior, r1_padded.ravel(), np.arange(5) * (window - 1))

    return pool, scores, behavior, window


def _bf16_round(arr: np.ndarray) -> np.ndarray:
    u = (arr.astype(np.float32).view(np.uint32) >> 16) << 16
    return u.view(np.float32)


@pytest.mark.parametrize("remove", ["top", "bottom"])
@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.0])
def test_mask_pool_tokens_matches_bruteforce(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remove: str, fraction: float):
    pool, scores, behavior, window = _make_synthetic_pool(tmp_path, monkeypatch, window=16)
    out = tmp_path / f"mask_{remove}_{fraction}"
    midspeed.mask_pool_tokens(pool, scores, behavior, remove, fraction, seed=0, out=out)

    # Verify exact file sizes match token counts (including tail!)
    toks_a = np.fromfile(pool / "a" / "f0.npy", dtype=np.uint32)
    toks_b = np.fromfile(pool / "b" / "f1.npy", dtype=np.uint32)
    mask_a = np.fromfile(out / "a" / "f0.npy", dtype=np.bool_)
    mask_b = np.fromfile(out / "b" / "f1.npy", dtype=np.bool_)
    assert len(mask_a) == len(toks_a)
    assert len(mask_b) == len(toks_b)

    # Tail tokens, position-0 tokens, all-pad window, and <|pad|> tokens must remain True.
    assert mask_a[3 * window :].all()
    assert mask_a[2 * window : 3 * window].all()
    assert mask_a[0] and mask_a[window] and mask_b[0] and mask_b[window]
    assert mask_a[toks_a == midspeed.PAD].all()

    # Build brute-force reference from the exact bf16 scores read back from disk.
    ref_vals = []
    ref_masked = []
    for shard_name, rel, toks, mask in [
        ("shard_000", "a/f0.npy", toks_a, mask_a),
        ("shard_001", "b/f1.npy", toks_b, mask_b),
    ]:
        rows = midspeed._read_bergson_scores(scores / shard_name / "scores")[:, 0]
        for w in range(2):
            ids = toks[w * window : (w + 1) * window]
            valid = ids[1:] != midspeed.PAD
            n_valid = int(valid.sum())
            w_scores = rows[w * (window - 1) : (w + 1) * (window - 1)] * float(n_valid)
            w_mask = mask[w * window + 1 : (w + 1) * window]
            ref_vals.append(w_scores[valid])
            ref_masked.append(~w_mask[valid])

    all_vals = np.concatenate(ref_vals)
    all_removed = np.concatenate(ref_masked)
    k = round(fraction * len(all_vals))
    assert int(all_removed.sum()) == k

    if 0 < k < len(all_vals):
        # Every removed token must be >= (top) or <= (bottom) every kept token.
        removed_vals = all_vals[all_removed]
        kept_vals = all_vals[~all_removed]
        if remove == "top":
            assert removed_vals.min() >= kept_vals.max()
        else:
            assert removed_vals.max() <= kept_vals.min()

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["scored_tokens"] == len(all_vals)
    assert manifest["removed_tokens"] == k
    assert manifest["total_tokens"] == len(toks_a) + len(toks_b)


def test_mask_pool_tokens_random(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pool, _, _, window = _make_synthetic_pool(tmp_path, monkeypatch, window=16)
    out1 = tmp_path / "rand1"
    out2 = tmp_path / "rand2"
    midspeed.mask_pool_tokens(pool, None, None, "random", 0.20, seed=7, out=out1)
    midspeed.mask_pool_tokens(pool, None, None, "random", 0.20, seed=7, out=out2)

    for rel in ("a/f0.npy", "b/f1.npy"):
        m1 = np.fromfile(out1 / rel, dtype=np.bool_)
        m2 = np.fromfile(out2 / rel, dtype=np.bool_)
        assert np.array_equal(m1, m2)

    manifest = json.loads((out1 / "manifest.json").read_text())
    assert manifest["removed_tokens"] == round(0.20 * manifest["scored_tokens"])
    # Position 0 and PAD tokens never masked
    toks_a = np.fromfile(pool / "a" / "f0.npy", dtype=np.uint32)
    mask_a = np.fromfile(out1 / "a" / "f0.npy", dtype=np.bool_)
    assert mask_a[toks_a == midspeed.PAD].all()
    assert mask_a[0] and mask_a[window]
