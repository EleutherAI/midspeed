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
    if a.cmd in ("filter", "sft-filter", "sft-mask") and ((a.scores is None) != (a.remove == "random") or (a.scores is None) != (a.behavior is None)):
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
