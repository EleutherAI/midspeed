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


def test_query_advantages_drops_inactive_groups_and_residualizes_length():
    # Group a: active, negatively correlated with length.
    # Group b: constant reward (must be dropped).
    # Group c: singleton (must be dropped).
    # Group d: active, positive correlation with length.
    groups = ["a", "a", "a", "b", "b", "c", "d", "d"]
    rewards = [5.0, 1.0, -3.0, 4.0, 4.0, 2.0, 4.0, -2.0]
    lengths = [10, 50, 90, 20, 80, 30, 80, 40]
    qa = midspeed.query_advantages(groups, rewards, lengths, residualize_length=True)

    assert qa.indices == [0, 1, 2, 6, 7]
    adv = np.array(qa.advantages)
    # Each active group stays zero-mean.
    assert abs(adv[:3].sum()) < 1e-12
    assert abs(adv[3:].sum()) < 1e-12
    # Linear correlation with within-group centered length is removed.
    clen = np.array([-40.0, 0.0, 40.0, 20.0, -20.0])
    assert abs(float(np.dot(adv, clen))) < 1e-10


def test_query_advantages_raises_when_no_group_has_differing_rewards():
    import pytest

    with pytest.raises(ValueError, match="no prompt groups have differing rewards"):
        midspeed.query_advantages(["a", "a", "b"], [5.0, 5.0, 1.0], [10, 20, 30])


def test_query_advantages_rejects_non_finite_rewards():
    import pytest

    with pytest.raises(ValueError, match="rewards must be finite"):
        midspeed.query_advantages(["a", "a", "a"], [1.0, float("nan"), 2.0], [10, 20, 30])


def test_example_label_counts_handles_empty_examples(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    np.array([0, 1, 1, 0, 1], dtype=bool).tofile(pool / "labels_mask_0000.npy")
    bounds = np.array([0, 0, 3, 3, 5, 5], dtype=np.int64)
    assert midspeed._example_label_counts(pool, bounds).tolist() == [0, 2, 0, 1, 0]


def test_sft_filter_weights_by_label_tokens_and_uses_token_budget(tmp_path):
    import json

    pool, scores = _fake_sft_pool(tmp_path)
    # Example label counts: ex0=1 (score -1 -> -1), ex1=2 (score 9 -> 18), ex2=1 (score 5 -> 5), ex3=1 (score 0.5 -> 0.5).
    # Total label tokens = 5. Removing 40% (2 label tokens) removes only ex1 (which has 2 label tokens).
    out = tmp_path / "top_tok"
    midspeed.filter_sft_pool(
        pool, scores, "both_sides", "top", 0.4, 0, out, weight_by_labels=True, budget="tokens"
    )
    # Kept examples: 0 (tokens 0..2), 2 (token 5), 3 (tokens 6..8).
    assert np.fromfile(out / "token_ids_part_0000.npy", dtype=np.uint32).tolist() == [0, 1, 5, 6, 7]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["weight_by_labels"] is True
    assert manifest["budget"] == "tokens"
    assert manifest["removed_examples"] == 1
    assert manifest["removed_label_tokens"] == 2


def test_filter_scores_zero_windows_as_zero(tmp_path, monkeypatch):
    import json

    # Shard 0 scores only windows 0 and 2 of a.npy; window 1 is recorded in zero_windows.json.
    pool, scores = _fake_scored_pool(tmp_path, monkeypatch, [1.0, 8.0], [4.0, -2.0])
    (scores / "shard_000" / "index.json").write_text(
        json.dumps([{"path": "s/a.npy", "start": 0, "windows": 1}, {"path": "s/a.npy", "start": 2, "windows": 1}])
    )
    (scores / "shard_000" / "zero_windows.json").write_text(json.dumps([["s/a.npy", 1]]))
    out = tmp_path / "top"
    midspeed.filter_pool(pool, scores, "bold_formatting", "top", 0.4, 0, out)
    # Top 2 of 5 windows: (a, 2) = 8.0 and (b, 0) = 4.0. Zero window (a, 1) stays.
    assert np.fromfile(out / "s" / "a.npy", dtype=np.uint32).tolist() == list(range(8))
    assert np.fromfile(out / "s" / "b.npy", dtype=np.uint32).tolist() == [104, 105, 106, 107]


def test_prep_shard_splits_around_all_pad_windows(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(midspeed.Path(__file__).resolve().parent.parent / "jobs"))
    import prep_shard

    monkeypatch.setattr(prep_shard, "WINDOW", 4)
    pool = tmp_path / "pool"
    pool.mkdir()
    pad = prep_shard.PAD
    # Window 0: normal; Window 1: all-pad; Window 2: partial pad; Window 3: non-pad pos 0, all-pad targets.
    data = np.array([1, 2, 3, 4, pad, pad, pad, pad, pad, 9, pad, pad, 5, pad, pad, pad], dtype=np.uint32)
    data.tofile(pool / "a.npy")
    split = prep_shard._split_nonpad_windows(pool, [{"path": "a.npy", "start": 0, "windows": 4}])
    assert split.scored == [{"path": "a.npy", "start": 0, "windows": 1}, {"path": "a.npy", "start": 2, "windows": 1}]
    assert split.zero_windows == [["a.npy", 1], ["a.npy", 3]]


def test_check_gate1_streams_exact_cosine_and_detects_nans(tmp_path, capsys):
    import json
    import sys

    import pytest

    sys.path.insert(0, str(midspeed.Path(__file__).resolve().parent.parent / "jobs"))
    import check_gate1

    root = tmp_path / "queries"
    for b, vals in (("both_sides", [1.0, 0.0, 0.0, 1.0]), ("bold_formatting", [1.0, 0.0, 0.0, -1.0])):
        d = root / b / "query"
        d.mkdir(parents=True)
        np.array(vals, dtype="<f4").tofile(d / "gradients.bin")
        (d / "info.json").write_text(
            json.dumps({"num_grads": 1, "grad_sizes": {"m0": 2, "m1": 2}, "base_dtype": "float32"})
        )
    sys.argv = ["check_gate1.py", str(root), "both_sides", "bold_formatting"]
    check_gate1.main()
    out = capsys.readouterr().out
    assert "cos(both_sides, bold_formatting) = +0.0000" in out

    # NaN in gradients.bin must fail the gate.
    np.array([1.0, float("nan"), 0.0, 1.0], dtype="<f4").tofile(root / "both_sides" / "query" / "gradients.bin")
    with pytest.raises(ValueError, match="non-finite"):
        check_gate1.main()
