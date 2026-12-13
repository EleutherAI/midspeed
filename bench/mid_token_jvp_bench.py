"""Benchmark PR #626 (feat/fused-sdpa-jvp) output_token_influence on OLMo-3 7B."""

import gc
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_from_disk

from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import IndexConfig, PreprocessConfig, ScoreConfig
from bergson.score.output_influence import output_token_influence, query_directions
from bergson.score.score import create_scorer
from bergson.utils.sdpa_jvp import check_sdpa_jvp_compatible
from bergson.utils.worker_utils import setup_model_and_peft


def main():
    w = Path(os.environ["W"])
    ds_path = Path(os.environ["DS_PATH"])
    query_path = Path(os.environ["QUERY_PATH"])
    tmp_out = Path(os.environ["TMP_OUT"])

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch={torch.__version__} CUDA={torch.version.cuda}")
    ds = load_from_disk(str(ds_path))
    print(f"Loaded {len(ds)} real midtraining windows (len[0]={len(ds[0]['input_ids'])})")

    index_cfg = IndexConfig(
        run_path=str(tmp_out / "scores"),
        model=str(w / "models" / "olmo3-7b-main"),
        precision="bf16",
        token_batch_size=8192,
        max_batch_size=1,
        loss_reduction="mean",
        attribute_tokens=True,
    )
    score_cfg = ScoreConfig(
        query_path=str(query_path),
        precision="bf16",
        token_influence="output",
    )
    preprocess_cfg = PreprocessConfig()

    t0 = time.time()
    model, target_modules = setup_model_and_peft(index_cfg, use_kernels=False)
    check_sdpa_jvp_compatible(model)
    model.eval()
    print(
        f"Model loaded in {time.time() - t0:.1f}s "
        f"(attn_impl={getattr(model.config, '_attn_implementation', None)})"
    )

    device = torch.device("cuda:0")
    scorer = create_scorer(
        tmp_out / "scores.part",
        ds.select(range(8)),
        score_cfg,
        preprocess_cfg,
        device=device,
        dtype=torch.bfloat16,
        attribute_tokens=True,
    )
    directions = query_directions(
        model,
        scorer.query_grads_t,
        GradientCollector.discover_targets(
            model.base_model,
            target_modules,
            index_cfg.include_bias,
            index_cfg.filter_modules,
        ),
    )
    print(f"Loaded query directions for {len(directions)} modules")

    # Build a batch of 8 real 8,192-token windows
    raw = [ds[i]["input_ids"][:8192] for i in range(8)]
    x_full = torch.tensor(raw, dtype=torch.long, device=device)

    # 1. Parity check at S=2048 and S=4096 (B=1)
    print("\n=== PARITY CHECK (Triton vs Eager Math) ===")
    for seq_len in (2048, 4096):
        x = x_full[:1, :seq_len]
        index_cfg.force_math_sdp = False
        r_triton, l_triton = output_token_influence(model, x, x, directions, index_cfg)
        torch.cuda.synchronize()
        index_cfg.force_math_sdp = True
        r_eager, l_eager = output_token_influence(model, x, x, directions, index_cfg)
        torch.cuda.synchronize()

        a = r_triton.flatten().double()
        b = r_eager.flatten().double()
        cos = torch.nn.functional.cosine_similarity(a[None], b[None]).item()
        max_abs = (a - b).abs().max().item()
        rel_l2 = (a - b).norm().item() / b.norm().clamp_min(1e-12).item()
        nans = torch.isnan(r_triton).sum().item()
        print(
            f"S={seq_len:4d}: cos={cos:.6f} rel_l2={rel_l2:.6f} "
            f"max_abs={max_abs:.3e} nans={nans} "
            f"loss_diff={abs(l_triton.item() - l_eager.item()):.3e}"
        )

    # 2. Throughput & VRAM sweep at S=8,192
    print("\n=== THROUGHPUT & VRAM SWEEP (OLMo-3 7B, S=8192, bf16) ===")
    print(
        f"{'Mode':>8s} | {'B':>2s} | {'Med ms':>8s} | {'tok/s/GPU':>10s} | "
        f"{'Peak GB':>8s} | {'10B GPU-h':>10s} | {'NaNs':>5s}"
    )
    print("-" * 68)
    configs = [
        ("eager", True, 1),
        ("triton", False, 1),
        ("triton", False, 2),
        ("triton", False, 4),
        ("triton", False, 6),
        ("triton", False, 8),
    ]
    for mode, force_math, bsz in configs:
        index_cfg.force_math_sdp = force_math
        x = x_full[:bsz, :8192]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # Warmup
            for _ in range(2):
                r, _ = output_token_influence(model, x, x, directions, index_cfg)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            times = []
            nans = 0
            for _ in range(5):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                r, _ = output_token_influence(model, x, x, directions, index_cfg)
                e_ev.record()
                torch.cuda.synchronize()
                times.append(s_ev.elapsed_time(e_ev))
                nans += int(torch.isnan(r).sum().item())
            times.sort()
            med_ms = times[len(times) // 2]
            tok_s = (bsz * 8192) / (med_ms / 1000.0)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            gpu_h_10b = 9.993e9 / tok_s / 3600.0
            print(
                f"{mode:>8s} | {bsz:2d} | {med_ms:8.1f} | {tok_s:10.0f} | "
                f"{peak_gb:8.2f} | {gpu_h_10b:10.1f} | {nans:5d}"
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{mode:>8s} | {bsz:2d} | {'OOM':>8s} | {'-':>10s} | {'OOM':>8s} | {'-':>10s} | {'-':>5s}")


if __name__ == "__main__":
    main()
