"""Standalone loader for EleutherAI/midspeed-scores.

Maps upstream public datasets (allenai/Dolci-Think-SFT-7B and the OLMo-3 100B
Dolmino midtraining mix on olmo-data.org) to exact per-token EK-FAC influence
scores stored as little-endian bfloat16 binaries (.bf16.bin).

Supports both local downloads (local_dir=...) and direct HTTP byte-range reads
from Hugging Face / olmo-data.org without downloading the full 66 GB archive.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEFAULT_REPO_ID = "EleutherAI/midspeed-scores"
BEHAVIORS = ("bold_formatting", "both_sides", "refuse_redirect")
SFT_TOKENIZER = "allenai/Olmo-3-7B-Think-SFT"
MID_TOKENIZER = "allenai/Olmo-3-1025-7B"
OLMO_DATA_BASE = "https://olmo-data.org/preprocessed/dolma3-dolmino-official/100B/allenai/dolma3-tokenizer"
WINDOW = 8192
EOS_ID = 100257
PAD_ID = 100277
MAX_SFT_TOKENS = 8192
_HEADER = "<|im_start|>assistant\n"
_IM_END = "<|im_end|>"
_EOS_TEXT = "<|endoftext|>"
_HTTP_HEADERS = {"User-Agent": "midspeed-scores/0.1"}


class SftExampleScores(NamedTuple):
    """Aligned tokens and per-token EK-FAC influence scores for one SFT example."""

    example_idx: int
    id: str
    source: str
    token_ids: np.ndarray
    tokens: list[str]
    scores: np.ndarray
    is_assistant: np.ndarray
    doc_score: float


class MidWindowScores(NamedTuple):
    """Aligned tokens and per-token EK-FAC influence scores for one 8,192-token midtraining window."""

    window_idx: int
    path: str
    label: str
    window_in_file: int
    token_ids: np.ndarray
    tokens: list[str]
    scores: np.ndarray
    is_valid: np.ndarray
    win_score: float


def bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Decode little-endian raw bfloat16 uint16 values to float32."""
    arr = np.asarray(raw_u16, dtype="<u2")
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Encode finite float32 values to round-to-nearest-even little-endian bfloat16 uint16."""
    arr = np.asarray(values, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("cannot encode non-finite values to bfloat16")
    u = arr.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype("<u2")
    if ((out & np.uint16(0x7FFF)) == np.uint16(0x7F80)).any():
        raise OverflowError(
            "float32 value overflowed to infinity during bfloat16 rounding"
        )
    return out


def encode_sft_messages(
    tokenizer: Any, messages: list[dict[str, str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a Dolci-Think-SFT message list identically to prep_sft_pool.py."""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = np.array(enc["input_ids"], dtype=np.uint32)
    starts = np.array([lo for lo, _ in enc["offset_mapping"]], dtype=np.int64)
    mask = np.zeros(len(token_ids), dtype=bool)
    cursor = 0
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        turn = (
            _HEADER
            + msg["content"]
            + (_EOS_TEXT if i == len(messages) - 1 else _IM_END)
        )
        at = text.find(turn, cursor)
        if at < 0:
            raise ValueError(f"assistant turn {i} not found in rendered chat template")
        lo, cursor = at + len(_HEADER), at + len(turn)
        mask |= (starts >= lo) & (starts < cursor)
    if (
        len(token_ids) > MAX_SFT_TOKENS
        or len(token_ids) == 0
        or int(token_ids[-1]) != EOS_ID
        or not mask.any()
    ):
        raise ValueError("conversation does not satisfy SFT pool inclusion rules")
    return token_ids, mask


def _as_path(p: str | Path | None) -> Path | None:
    return Path(p) if p is not None else None


def _resolve_metadata_path(
    rel_path: str, *, repo_id: str, local_dir: Path | None
) -> Path:
    if local_dir is not None:
        return local_dir / rel_path
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
    )


def _http_read_range(
    url: str, byte_offset: int, byte_len: int, *, tries: int = 4
) -> bytes:
    headers = {
        **_HTTP_HEADERS,
        "Range": f"bytes={byte_offset}-{byte_offset + byte_len - 1}",
    }
    last_err: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise OSError(
                        f"server ignored Range header for {url} (HTTP {resp.status}, expected 206)"
                    )
                data = resp.read()
            if len(data) != byte_len:
                raise OSError(
                    f"short HTTP range read on {url}: expected {byte_len} bytes, got {len(data)}"
                )
            return data
        except OSError as exc:
            last_err = exc
            if attempt + 1 < tries:
                time.sleep(2**attempt)
    assert last_err is not None
    raise last_err


def _read_byte_range(
    rel_path: str,
    byte_offset: int,
    byte_len: int,
    *,
    repo_id: str,
    local_dir: Path | None,
) -> bytes:
    if local_dir is not None:
        with open(local_dir / rel_path, "rb") as fh:
            fh.seek(byte_offset)
            data = fh.read(byte_len)
        if len(data) != byte_len:
            raise OSError(
                f"short read on {rel_path}: expected {byte_len} bytes, got {len(data)}"
            )
        return data
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo_id=repo_id, filename=rel_path, repo_type="dataset")
    return _http_read_range(url, byte_offset, byte_len)


def _read_midtraining_tokens(
    path: str, window_in_file: int, *, pool_dir: Path | None
) -> np.ndarray:
    byte_offset = window_in_file * WINDOW * 4
    byte_len = WINDOW * 4
    if pool_dir is not None:
        with open(pool_dir / path, "rb") as fh:
            fh.seek(byte_offset)
            data = fh.read(byte_len)
        if len(data) != byte_len:
            raise OSError(
                f"short token read on {path} window {window_in_file}: got {len(data)} bytes"
            )
    else:
        data = _http_read_range(f"{OLMO_DATA_BASE}/{path}", byte_offset, byte_len)
    return np.frombuffer(data, dtype="<u4").copy()


def load_sft_index(
    *, repo_id: str = DEFAULT_REPO_ID, local_dir: str | Path | None = None
) -> pa.Table:
    """Load sft/index.parquet containing example IDs, token offsets, and document scores."""
    return pq.read_table(
        _resolve_metadata_path(
            "sft/index.parquet", repo_id=repo_id, local_dir=_as_path(local_dir)
        )
    )


def load_midtraining_windows(
    *, repo_id: str = DEFAULT_REPO_ID, local_dir: str | Path | None = None
) -> pa.Table:
    """Load midtraining/windows.parquet containing window metadata, shard offsets, and window scores."""
    return pq.read_table(
        _resolve_metadata_path(
            "midtraining/windows.parquet",
            repo_id=repo_id,
            local_dir=_as_path(local_dir),
        )
    )


def load_sft_example(
    dolci_row: dict[str, Any],
    behavior: str,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    local_dir: str | Path | None = None,
    tokenizer: Any | None = None,
    sft_index: pa.Table | None = None,
    id_to_row: dict[str, int] | None = None,
) -> SftExampleScores:
    """Align a Dolci-Think-SFT-7B row with its exact per-token influence scores.

    Args:
        dolci_row: Row dict from allenai/Dolci-Think-SFT-7B with keys 'id' and 'messages'.
        behavior: One of 'bold_formatting', 'both_sides', 'refuse_redirect'.
        repo_id: Hugging Face dataset repository ID.
        local_dir: Optional local mirror of the dataset repository.
        tokenizer: Optional pre-loaded allenai/Olmo-3-7B-Think-SFT tokenizer.
        sft_index: Optional pre-loaded sft/index.parquet PyArrow table.
        id_to_row: Optional dict mapping example id -> row index in sft_index for O(1) lookups.
    """
    if behavior not in BEHAVIORS:
        raise ValueError(f"behavior must be one of {BEHAVIORS}, got {behavior!r}")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(SFT_TOKENIZER)
    local_path = _as_path(local_dir)
    table = (
        sft_index
        if sft_index is not None
        else load_sft_index(repo_id=repo_id, local_dir=local_path)
    )
    target_id = str(dolci_row["id"])
    if id_to_row is not None:
        if target_id not in id_to_row:
            raise KeyError(
                f"SFT example id {target_id!r} is not in the 1B midspeed SFT pool"
            )
        row_pos = id_to_row[target_id]
    else:
        found = pc.index(table.column("id"), target_id).as_py()
        if found is None or found < 0:
            raise KeyError(
                f"SFT example id {target_id!r} is not in the 1B midspeed SFT pool"
            )
        row_pos = int(found)

    example_idx = int(table.column("example_idx")[row_pos].as_py())
    source = str(table.column("source")[row_pos].as_py())
    tok_start = int(table.column("token_start")[row_pos].as_py())
    tok_len = int(table.column("token_len")[row_pos].as_py())
    n_asst = int(table.column("n_assistant_tokens")[row_pos].as_py())
    doc_score = float(table.column(f"doc_score_{behavior}")[row_pos].as_py())

    token_ids, is_assistant = encode_sft_messages(tokenizer, dolci_row["messages"])
    if len(token_ids) != tok_len or int(is_assistant.sum()) != n_asst:
        raise ValueError(
            f"tokenization mismatch for {target_id}: got len={len(token_ids)} (expected {tok_len}), "
            f"asst={int(is_assistant.sum())} (expected {n_asst})"
        )

    raw = _read_byte_range(
        f"sft/scores/{behavior}.bf16.bin",
        tok_start * 2,
        tok_len * 2,
        repo_id=repo_id,
        local_dir=local_path,
    )
    scores = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2"))
    tokens = [tokenizer.decode([int(t)]) for t in token_ids]
    return SftExampleScores(
        example_idx=example_idx,
        id=target_id,
        source=source,
        token_ids=token_ids,
        tokens=tokens,
        scores=scores,
        is_assistant=is_assistant,
        doc_score=doc_score,
    )


def load_midtraining_window(
    window_idx: int,
    behavior: str,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    local_dir: str | Path | None = None,
    pool_dir: str | Path | None = None,
    tokenizer: Any | None = None,
    windows_table: pa.Table | None = None,
) -> MidWindowScores:
    """Fetch one 8,192-token midtraining window and its exact per-token influence scores.

    Args:
        window_idx: Global window index (0 .. 1,219,711) from midtraining/windows.parquet.
        behavior: One of 'bold_formatting', 'both_sides', 'refuse_redirect'.
        repo_id: Hugging Face dataset repository ID.
        local_dir: Optional local mirror of the dataset repository.
        pool_dir: Optional local copy of the midtraining .npy pool (avoids fetching from olmo-data.org).
        tokenizer: Optional pre-loaded allenai/Olmo-3-1025-7B tokenizer.
        windows_table: Optional pre-loaded midtraining/windows.parquet PyArrow table.
    """
    if behavior not in BEHAVIORS:
        raise ValueError(f"behavior must be one of {BEHAVIORS}, got {behavior!r}")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MID_TOKENIZER)
    local_path = _as_path(local_dir)
    pool_path = _as_path(pool_dir)
    table = (
        windows_table
        if windows_table is not None
        else load_midtraining_windows(repo_id=repo_id, local_dir=local_path)
    )
    if not 0 <= window_idx < table.num_rows:
        raise IndexError(f"window_idx {window_idx} out of range [0, {table.num_rows})")

    path = str(table.column("path")[window_idx].as_py())
    label = str(table.column("label")[window_idx].as_py())
    win_in_file = int(table.column("window_in_file")[window_idx].as_py())
    n_valid = int(table.column("n_valid_tokens")[window_idx].as_py())
    shard_id = int(table.column("shard_id")[window_idx].as_py())
    offset_in_shard = int(table.column("offset_in_shard")[window_idx].as_py())
    win_score = float(table.column(f"win_score_{behavior}")[window_idx].as_py())

    token_ids = _read_midtraining_tokens(path, win_in_file, pool_dir=pool_path)
    is_valid = np.zeros(WINDOW, dtype=bool)
    is_valid[1:] = token_ids[1:] != PAD_ID
    if int(is_valid.sum()) != n_valid:
        raise ValueError(
            f"window {window_idx} ({path}:{win_in_file}) valid count {int(is_valid.sum())} != {n_valid}"
        )

    raw = _read_byte_range(
        f"midtraining/scores/{behavior}/shard_{shard_id:03d}.bf16.bin",
        offset_in_shard * WINDOW * 2,
        WINDOW * 2,
        repo_id=repo_id,
        local_dir=local_path,
    )
    scores = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2"))
    tokens = [tokenizer.decode([int(t)]) for t in token_ids]
    return MidWindowScores(
        window_idx=window_idx,
        path=path,
        label=label,
        window_in_file=win_in_file,
        token_ids=token_ids,
        tokens=tokens,
        scores=scores,
        is_valid=is_valid,
        win_score=win_score,
    )
