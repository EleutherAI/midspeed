import numpy as np

import midspeed


def test_plan_pool_takes_the_fraction_of_each_label_with_one_partial_file():
    files = [("a", f"a/{i}.npy") for i in range(5)] + [("b", "b/0.npy")]
    sizes = {p: 100 for _, p in files}
    plan = midspeed._plan_pool(files, sizes, 0.25, seed=0)

    taken = {lab: sum(f.take_tokens for f in plan if f.label == lab) for lab in "ab"}
    assert taken == {"a": 125, "b": 25}
    partial = [f for f in plan if f.take_tokens < f.size_tokens]
    assert [(f.label, f.take_tokens) for f in partial] == [("a", 25), ("b", 25)]
    assert plan == midspeed._plan_pool(files, sizes, 0.25, seed=0)


def test_cut_after_last_eos_keeps_only_whole_documents(tmp_path):
    path = tmp_path / "x.npy"
    eos = midspeed.EOS
    np.array([5, 6, eos, 7, eos, 8, 9], dtype=np.uint32).tofile(path)
    midspeed._cut_after_last_eos(path)
    assert np.fromfile(path, dtype=np.uint32).tolist() == [5, 6, eos, 7, eos]


def test_download_prefix_resumes_a_connection_that_closes_early(tmp_path, monkeypatch):
    import io
    import re

    data = bytes(range(200))
    calls = []

    def fake_urlopen(req, timeout):
        start, end = map(int, re.match(r"bytes=(\d+)-(\d+)", req.headers["Range"]).groups())
        calls.append(start)
        part = data[start : end + 1]
        return io.BytesIO(part[:50] if len(calls) == 1 else part)

    monkeypatch.setattr(midspeed.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "x.tmp"
    midspeed._download_prefix("http://x", dest, 120)
    assert dest.read_bytes() == data[:120]
    assert calls == [0, 50]


def _fake_scored_pool(tmp_path, monkeypatch, scores_a, scores_b):
    """A pool of 2 files with 3 and 2 windows of 4 tokens, scored in 2 shards for 2 behaviors."""
    import json

    monkeypatch.setattr(midspeed, "WINDOW", 4)
    pool = tmp_path / "pool"
    (pool / "s").mkdir(parents=True)
    np.arange(14, dtype=np.uint32).tofile(pool / "s" / "a.npy")  # 3 windows and a tail of 2 tokens
    np.arange(100, 108, dtype=np.uint32).tofile(pool / "s" / "b.npy")
    for shard, name, values in (("shard_000", "a", scores_a), ("shard_001", "b", scores_b)):
        d = tmp_path / "scores" / shard
        (d / "scores").mkdir(parents=True)
        (d / "behaviors.json").write_text(json.dumps(["both_sides", "bold_formatting"]))
        (d / "index.json").write_text(json.dumps([{"path": f"s/{name}.npy", "windows": len(values)}]))
        dtype = {"names": ["score_0", "written_0", "score_1", "written_1"],
                 "formats": ["bfloat16", "bool", "bfloat16", "bool"], "offsets": [0, 2, 4, 6], "itemsize": 8}
        raw = np.zeros(len(values), dtype={**dtype, "formats": ["<u2", "bool", "<u2", "bool"]})
        as_bf16 = (np.array(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        raw["score_0"], raw["score_1"] = 0, as_bf16
        raw["written_0"] = raw["written_1"] = True
        raw.tofile(d / "scores" / "scores.bin")
        (d / "scores" / "info.json").write_text(
            json.dumps({"num_rows": len(values), "num_scores": 2, "dtype": dtype})
        )
    return pool, tmp_path / "scores"


def test_filter_removes_the_top_windows_of_one_behavior_and_keeps_whole_windows(tmp_path, monkeypatch):
    pool, scores = _fake_scored_pool(tmp_path, monkeypatch, [1.0, -2.0, 8.0], [4.0, 0.5])
    out = tmp_path / "top"
    midspeed.filter_pool(pool, scores, "bold_formatting", "top", 0.4, 0, out)

    # 5 windows, 40% removed: the scores 8.0 (a, window 2) and 4.0 (b, window 0).
    assert np.fromfile(out / "s" / "a.npy", dtype=np.uint32).tolist() == list(range(8))
    assert np.fromfile(out / "s" / "b.npy", dtype=np.uint32).tolist() == [104, 105, 106, 107]

    out = tmp_path / "bottom"
    midspeed.filter_pool(pool, scores, "bold_formatting", "bottom", 0.2, 0, out)
    assert np.fromfile(out / "s" / "a.npy", dtype=np.uint32).tolist() == [0, 1, 2, 3, 8, 9, 10, 11]


def test_filter_refuses_scores_that_do_not_cover_the_pool(tmp_path, monkeypatch):
    import pytest

    pool, scores = _fake_scored_pool(tmp_path, monkeypatch, [1.0, -2.0, 8.0], [4.0])
    with pytest.raises(ValueError, match="scores for 4 windows, the pool has 5"):
        midspeed.filter_pool(pool, scores, "bold_formatting", "top", 0.2, 0, tmp_path / "out")


def test_filter_reads_shards_that_start_inside_a_file(tmp_path, monkeypatch):
    import json

    # Shard 0 holds windows 0 and 1 of a. Shard 1 holds window 2 of a, then b.
    pool, scores = _fake_scored_pool(tmp_path, monkeypatch, [1.0, -2.0], [8.0, 4.0, 0.5])
    index = [{"path": "s/a.npy", "start": 2, "windows": 1}, {"path": "s/b.npy", "start": 0, "windows": 2}]
    (scores / "shard_001" / "index.json").write_text(json.dumps(index))
    out = tmp_path / "top"
    midspeed.filter_pool(pool, scores, "bold_formatting", "top", 0.4, 0, out)

    assert np.fromfile(out / "s" / "a.npy", dtype=np.uint32).tolist() == list(range(8))
    assert np.fromfile(out / "s" / "b.npy", dtype=np.uint32).tolist() == [104, 105, 106, 107]


def _fake_sft_pool(tmp_path):
    """An SFT pool of 4 examples with 2, 3, 1 and 2 tokens, scored in 2 shards of 2 rows."""
    import json

    pool = tmp_path / "sft_pool"
    pool.mkdir()
    np.arange(8, dtype=np.uint32).tofile(pool / "token_ids_part_0000.npy")
    np.array([0, 1, 0, 1, 1, 1, 0, 1], dtype=bool).tofile(pool / "labels_mask_0000.npy")
    np.save(pool / "bounds.npy", np.array([0, 2, 5, 6, 8]))
    for shard, index, values in (("shard_000", [2, 0], [5.0, -1.0]), ("shard_001", [1, 3], [9.0, 0.5, 0.5, 0.5])):
        d = tmp_path / "sft_scores" / shard
        (d / "scores").mkdir(parents=True)
        (d / "behaviors.json").write_text(json.dumps(["both_sides"]))
        (d / "index.json").write_text(json.dumps(index))
        dtype = {"names": ["score_0", "written_0"], "formats": ["<f4", "bool"], "offsets": [0, 4], "itemsize": 8}
        raw = np.zeros(len(values), dtype=dtype)
        raw["score_0"], raw["written_0"] = values, True
        raw.tofile(d / "scores" / "scores.bin")
        (d / "scores" / "info.json").write_text(
            json.dumps({"num_rows": len(values), "num_scores": 1, "dtype": dtype})
        )
    return pool, tmp_path / "sft_scores"


def test_sft_filter_removes_the_top_examples_and_keeps_tokens_masks_and_bounds_aligned(tmp_path):
    pool, scores = _fake_sft_pool(tmp_path)
    out = tmp_path / "top"
    midspeed.filter_sft_pool(pool, scores, "both_sides", "top", 0.5, 0, out)
    # Scores by example: -1, 9, 5, 0.5. The top half is examples 1 and 2.
    assert np.fromfile(out / "token_ids_part_0000.npy", dtype=np.uint32).tolist() == [0, 1, 6, 7]
    assert np.fromfile(out / "labels_mask_0000.npy", dtype=bool).tolist() == [False, True, False, True]
    assert np.load(out / "bounds.npy").tolist() == [0, 2, 4]


def test_sft_filter_refuses_scores_that_do_not_cover_the_pool(tmp_path):
    import shutil

    import pytest

    pool, scores = _fake_sft_pool(tmp_path)
    shutil.rmtree(scores / "shard_001")
    with pytest.raises(ValueError, match="2 of 4 examples have no finite score"):
        midspeed.filter_sft_pool(pool, scores, "both_sides", "top", 0.5, 0, tmp_path / "out")


def _fake_token_scored_sft_pool(tmp_path):
    """An SFT pool of 3 examples with 3, 4 and 3 tokens and per-token scores in 2 shards.

    Bergson's row t of an example scores token t + 1, and rows are scaled by 1 / (label tokens).
    Label tokens: 1, 2 (example 0); 5, 6 (example 1); 8 (example 2).
    """
    import json

    pool = tmp_path / "sft_pool"
    pool.mkdir()
    np.arange(10, dtype=np.uint32).tofile(pool / "token_ids_part_0000.npy")
    np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 0], dtype=bool).tofile(pool / "labels_mask_0000.npy")
    np.save(pool / "bounds.npy", np.array([0, 3, 7, 10]))
    # Token scores as labels: token 1 = 2, token 2 = 8, token 5 = 1, token 6 = -2, token 8 = 3.
    # Rows for tokens 4 and 9 are not labels and must not count.
    for shard, index, rows in (("shard_000", [2, 0], [[3.0, 9.0], [1.0, 4.0]]), ("shard_001", [1], [[7.0, 0.5, -1.0]])):
        d = tmp_path / "sft_scores" / shard
        (d / "scores").mkdir(parents=True)
        (d / "behaviors.json").write_text(json.dumps(["refuse_redirect"]))
        (d / "index.json").write_text(json.dumps(index))
        values = [v for r in rows for v in r]
        dtype = {"names": ["score_0", "written_0"], "formats": ["<f4", "bool"], "offsets": [0, 4], "itemsize": 8}
        raw = np.zeros(len(values), dtype=dtype)
        raw["score_0"], raw["written_0"] = values, True
        raw.tofile(d / "scores" / "scores.bin")
        np.save(d / "scores" / "offsets.npy", np.cumsum([0] + [len(r) for r in rows]))
        (d / "scores" / "info.json").write_text(json.dumps({"num_rows": len(values), "num_scores": 1, "dtype": dtype}))
    return pool, tmp_path / "sft_scores"


def test_sft_mask_takes_the_top_label_tokens_out_of_the_loss_and_keeps_every_token(tmp_path):
    pool, scores = _fake_token_scored_sft_pool(tmp_path)
    out = tmp_path / "top"
    midspeed.mask_sft_tokens(pool, scores, "refuse_redirect", "top", 0.4, 0, out)
    # The top 2 of the 5 label tokens are token 2 (8) and token 8 (3).
    assert np.fromfile(out / "labels_mask_0000.npy", dtype=bool).astype(int).tolist() == [0, 1, 0, 0, 0, 1, 1, 0, 0, 0]
    assert np.fromfile(out / "token_ids_part_0000.npy", dtype=np.uint32).tolist() == list(range(10))
    assert np.load(out / "bounds.npy").tolist() == [0, 3, 7, 10]


def test_sft_mask_random_takes_the_fraction_of_label_tokens_only(tmp_path):
    pool, _ = _fake_token_scored_sft_pool(tmp_path)
    out = tmp_path / "random"
    midspeed.mask_sft_tokens(pool, None, None, "random", 0.4, 0, out)
    kept = np.fromfile(out / "labels_mask_0000.npy", dtype=bool)
    original = np.fromfile(pool / "labels_mask_0000.npy", dtype=bool)
    assert kept.sum() == 3 and not (kept & ~original).any()


def test_sft_mask_refuses_a_store_whose_rows_do_not_match_the_tokens(tmp_path):
    import json

    import pytest

    pool, scores = _fake_token_scored_sft_pool(tmp_path)
    (scores / "shard_001" / "index.json").write_text(json.dumps([0]))
    with pytest.raises(ValueError, match="example 0 has 3 rows for 3 tokens"):
        midspeed.mask_sft_tokens(pool, scores, "refuse_redirect", "top", 0.4, 0, tmp_path / "out")


def test_sft_filter_ranks_examples_by_the_sum_of_their_token_rows(tmp_path):
    pool, scores = _fake_token_scored_sft_pool(tmp_path)
    out = tmp_path / "top"
    # Sums of the rows: example 0 = 5, example 1 = 6.5, example 2 = 12.
    midspeed.filter_sft_pool(pool, scores, "refuse_redirect", "top", 0.34, 0, out)
    assert np.load(out / "bounds.npy").tolist() == [0, 3, 7]
    assert np.fromfile(out / "token_ids_part_0000.npy", dtype=np.uint32).tolist() == list(range(7))
