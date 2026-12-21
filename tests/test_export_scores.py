"""Unit and round-trip tests for scripts/export_scores_release.py and scripts/load_scores.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import export_scores_release as exp
import load_scores as ls

import midspeed


class _DummyTokenizer:
    """Minimal deterministic tokenizer matching prep_sft_pool.py chat-template rules."""

    def __init__(self) -> None:
        self._vocab = {i: f"t{i}" for i in range(256)}
        self._vocab[ls.EOS_ID] = ls._EOS_TEXT
        self._vocab[ls.PAD_ID] = "<|pad|>"

    def __len__(self) -> int:
        return 256

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._vocab.get(int(i), f"<{i}>") for i in ids)

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = False
    ) -> str:
        assert not tokenize
        parts = []
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                end = ls._EOS_TEXT if i == len(messages) - 1 else ls._IM_END
                parts.append(ls._HEADER + m["content"] + end)
            else:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}{ls._IM_END}")
        return "".join(parts)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        while i < len(text):
            if text.startswith(ls._EOS_TEXT, i):
                ids.append(ls.EOS_ID)
                offsets.append((i, i + len(ls._EOS_TEXT)))
                i += len(ls._EOS_TEXT)
            else:
                ids.append(ord(text[i]) % 200)
                offsets.append((i, i + 1))
                i += 1
        return {"input_ids": ids, "offset_mapping": offsets}


def _write_bergson_token_shard(
    shard_dir: Path,
    behavior: str,
    index: object,
    raw_rows: list[np.ndarray],
    zero_windows: list | None = None,
) -> None:
    scores_dir = shard_dir / "scores"
    scores_dir.mkdir(parents=True)
    (shard_dir / "behaviors.json").write_text(json.dumps([behavior]))
    (shard_dir / "index.json").write_text(json.dumps(index))
    if zero_windows:
        (shard_dir / "zero_windows.json").write_text(json.dumps(zero_windows))

    flat = (
        np.concatenate(raw_rows).astype(np.float32)
        if raw_rows
        else np.empty(0, dtype=np.float32)
    )
    offsets = np.concatenate(
        [[0], np.cumsum([len(r) for r in raw_rows], dtype=np.int64)]
    )
    np.save(scores_dir / "offsets.npy", offsets)

    dt = np.dtype(
        {
            "names": ["score_0", "written_0"],
            "formats": ["<u2", "bool"],
            "offsets": [0, 2],
            "itemsize": 8,
        }
    )
    arr = np.zeros(len(flat), dtype=dt)
    arr["score_0"] = ls.f32_to_bf16_u16(flat)
    arr["written_0"] = True
    arr.tofile(scores_dir / "scores.bin")
    (scores_dir / "info.json").write_text(
        json.dumps(
            {
                "attribute_tokens": True,
                "num_items": len(raw_rows),
                "num_rows": len(flat),
                "num_scores": 1,
                "dtype": {
                    "names": ["score_0", "written_0"],
                    "formats": ["bfloat16", "bool"],
                    "offsets": [0, 2],
                    "itemsize": 8,
                },
            }
        )
    )


def test_bf16_roundtrip_and_guards() -> None:
    vals = np.array(
        [0.0, -0.0, 1.3e-12, -7.6e-9, 1.037e-5, -2.742e-6, 0.08984, -12.5],
        dtype=np.float32,
    )
    u16 = ls.f32_to_bf16_u16(vals)
    decoded = ls.bf16_u16_to_f32(u16)
    np.testing.assert_allclose(decoded, vals, rtol=1e-2, atol=0.0)
    np.testing.assert_array_equal(ls.f32_to_bf16_u16(decoded), u16)
    with pytest.raises(ValueError):
        ls.f32_to_bf16_u16(np.array([np.nan], dtype=np.float32))
    with pytest.raises(OverflowError):
        ls.f32_to_bf16_u16(np.array([3.4028235e38], dtype=np.float32))


def test_topk_indices_stable_tie_breaking() -> None:
    vals = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5], dtype=np.float32)
    np.testing.assert_array_equal(
        exp._topk_indices(vals, 3, largest=True), np.array([0, 1, 2])
    )
    np.testing.assert_array_equal(
        exp._topk_indices(vals, 3, largest=False), np.array([5, 0, 1])
    )


def test_export_sft_and_load_roundtrip(tmp_path: Path) -> None:
    tok = _DummyTokenizer()
    msgs_list = [
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello world"},
        ],
        [
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "answer two"},
        ],
        [
            {"role": "user", "content": "q3"},
            {"role": "assistant", "content": "negative reply"},
        ],
    ]
    all_toks, all_masks, lengths = [], [], []
    for msgs in msgs_list:
        t, m = ls.encode_sft_messages(tok, msgs)
        all_toks.append(t)
        all_masks.append(m)
        lengths.append(len(t))

    pool = tmp_path / "sft" / "pool"
    pool.mkdir(parents=True)
    np.concatenate(all_toks).tofile(pool / "token_ids_part_0000.npy")
    full_mask = np.concatenate(all_masks)
    full_mask.tofile(pool / "labels_mask_0000.npy")
    bounds = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    np.save(pool / "bounds.npy", bounds)
    with open(pool / "rows.jsonl", "w") as fh:
        fh.writelines(
            json.dumps({"id": f"ex_{i}", "source": "src_a"}) + "\n"
            for i in range(len(msgs_list))
        )

    raw_rows = []
    for i, sc in enumerate([1.0e-4, 2.0e-5, -3.0e-4]):
        m = all_masks[i][1:]
        r = np.where(m, np.float32(sc), np.float32(0.0))
        if m.any():
            r[np.flatnonzero(m)[0]] *= 3.0
        raw_rows.append(r)

    scores_root = tmp_path / "sft" / "scores_token_v2"
    _write_bergson_token_shard(
        scores_root / "bold_formatting" / "shard_000",
        "bold_formatting",
        [0, 1, 2],
        raw_rows,
    )

    pools_v2 = tmp_path / "sft" / "pools_v2"
    for suffix, drop_idx in [("top10", 0), ("bottom10", 2)]:
        d = pools_v2 / f"bold_formatting_tok_bergson_{suffix}"
        d.mkdir(parents=True)
        kept = full_mask.copy()
        kept[bounds[drop_idx] : bounds[drop_idx + 1]] = False
        kept.tofile(d / "labels_mask_0000.npy")

    out = tmp_path / "release"
    exp.write_readme(out, k=2)
    exp.export_sft(
        pool,
        scores_root,
        pools_v2,
        out,
        k=2,
        tokenizer=tok,
        behaviors=("bold_formatting",),
    )

    # Verify labels_mask.packbits.bin exact round-trip.
    unpacked = np.unpackbits(
        np.fromfile(out / "sft" / "labels_mask.packbits.bin", dtype=np.uint8),
        bitorder="big",
    )
    np.testing.assert_array_equal(unpacked[: len(full_mask)].astype(bool), full_mask)

    # Verify Parquet internal consistency and rankings.
    tbl = pq.read_table(out / "examples" / "sft_bold_formatting.parquet")
    assert tbl.num_rows == 6 * 2
    by_sel: dict[str, list[dict]] = {}
    for row in tbl.to_pylist():
        by_sel.setdefault(row["selection"], []).append(row)
        sc_arr = np.array(row["token_scores"], dtype=np.float32)
        is_sc = np.array(row["is_scored"], dtype=bool)
        assert np.float32(sc_arr.sum(dtype=np.float64)) == pytest.approx(
            row["doc_score"], rel=0, abs=0
        )
        assert float(sc_arr[is_sc].max()) == row["max_token_score"]
        assert float(sc_arr[is_sc].min()) == row["min_token_score"]
    assert by_sel["top_doc"][0]["id"] == "ex_0"
    assert by_sel["bot_doc"][0]["id"] == "ex_2"
    assert by_sel["frac_top10_tok"][0]["id"] == "ex_0"
    assert by_sel["frac_bot10_tok"][0]["id"] == "ex_2"

    # Verify load_scores.py bit-exact round-trip (also passing str local_dir).
    loaded = ls.load_sft_example(
        {"id": "ex_0", "messages": msgs_list[0]},
        "bold_formatting",
        local_dir=str(out),
        tokenizer=tok,
    )
    assert loaded.id == "ex_0"
    assert loaded.scores[0] == 0.0
    np.testing.assert_array_equal(
        loaded.scores, np.array(by_sel["top_doc"][0]["token_scores"], dtype=np.float32)
    )


def test_export_midtraining_multishard_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_w = 16
    monkeypatch.setattr(exp, "WINDOW", small_w)
    monkeypatch.setattr(ls, "WINDOW", small_w)
    monkeypatch.setattr(midspeed, "WINDOW", small_w)

    tok = _DummyTokenizer()
    pool = tmp_path / "pool"
    (pool / "src").mkdir(parents=True)
    # 5 windows split across 2 output shards (bounds [0, 2, 5]) so entry spanning [0..3] crosses shard boundary.
    wins = [
        np.arange(1, small_w + 1, dtype=np.uint32),
        np.arange(20, 20 + small_w, dtype=np.uint32),
        np.arange(40, 40 + small_w, dtype=np.uint32),
        np.full(small_w, ls.PAD_ID, dtype=np.uint32),  # zero_window at idx 3
        np.arange(60, 60 + small_w, dtype=np.uint32),
    ]
    np.concatenate(wins).tofile(pool / "src" / "part-0.npy")
    (pool / "manifest.json").write_text(
        json.dumps(
            {
                "fraction": 0.1,
                "seed": 0,
                "files": [
                    {"label": "src", "path": "src/part-0.npy", "tokens": 5 * small_w}
                ],
            }
        )
    )

    scores_root = tmp_path / "scores_v2_tok"
    raw_rows = [
        np.full(small_w - 1, 1.0e-3, dtype=np.float32),
        np.full(small_w - 1, 3.0e-3, dtype=np.float32),
        np.full(small_w - 1, -1.0e-3, dtype=np.float32),
        np.full(small_w - 1, -5.0e-3, dtype=np.float32),
    ]
    raw_rows[1][2] = 9.0e-3
    _write_bergson_token_shard(
        scores_root / "refuse_redirect" / "shard_000",
        "refuse_redirect",
        [
            {"path": "src/part-0.npy", "start": 0, "windows": 3},
            {"path": "src/part-0.npy", "start": 4, "windows": 1},
        ],
        raw_rows,
        zero_windows=[["src/part-0.npy", 3]],
    )

    masks_root = tmp_path / "masks_v2_tok"
    for suffix, masked_win in [("top10", 1), ("bottom10", 4)]:
        d = masks_root / f"refuse_redirect_tok_{suffix}" / "src"
        d.mkdir(parents=True)
        m = np.ones(5 * small_w, dtype=bool)
        m[masked_win * small_w + 1 : (masked_win + 1) * small_w] = False
        m.tofile(d / "part-0.npy")

    out = tmp_path / "release"
    exp.export_midtraining(
        pool,
        scores_root,
        masks_root,
        out,
        k=2,
        tokenizer=tok,
        behaviors=("refuse_redirect",),
        n_shards=2,
    )

    wt = ls.load_midtraining_windows(local_dir=str(out))
    assert wt.num_rows == 5
    assert wt.column("n_valid_tokens").to_pylist() == [
        small_w - 1,
        small_w - 1,
        small_w - 1,
        0,
        small_w - 1,
    ]
    assert wt.column("shard_id").to_pylist() == [0, 0, 1, 1, 1]

    tbl = pq.read_table(out / "examples" / "midtraining_refuse_redirect.parquet")
    by_sel: dict[str, list[dict]] = {}
    for row in tbl.to_pylist():
        by_sel.setdefault(row["selection"], []).append(row)
        sc_arr = np.array(row["token_scores"], dtype=np.float32)
        is_sc = np.array(row["is_scored"], dtype=bool)
        assert np.float32(sc_arr[1:].sum(dtype=np.float64)) == pytest.approx(
            row["doc_score"], rel=0, abs=0
        )
        assert float(sc_arr[is_sc].max()) == row["max_token_score"]
        assert float(sc_arr[is_sc].min()) == row["min_token_score"]

    assert [r["window_idx"] for r in by_sel["top_doc"]] == [1, 0]
    assert [r["window_idx"] for r in by_sel["bot_doc"]] == [4, 2]

    # Verify shard-boundary window 2, top window 1, and zero-window 3 bit-for-bit via load_scores.py.
    for widx in (1, 2, 3, 4):
        mw = ls.load_midtraining_window(
            widx,
            "refuse_redirect",
            local_dir=str(out),
            pool_dir=str(pool),
            tokenizer=tok,
            windows_table=wt,
        )
        assert mw.scores[0] == 0.0
        if widx == 3:
            assert not mw.is_valid.any()
            assert (mw.scores == 0.0).all()
        else:
            assert mw.is_valid[1:].all()
    mw1 = ls.load_midtraining_window(
        1,
        "refuse_redirect",
        local_dir=out,
        pool_dir=pool,
        tokenizer=tok,
        windows_table=wt,
    )
    np.testing.assert_array_equal(
        mw1.scores, np.array(by_sel["top_doc"][0]["token_scores"], dtype=np.float32)
    )
