"""Throughput benchmark: the official OLMo-3 7B midtraining recipe on our own token files.

Copied from OLMo-core's src/scripts/official/OLMo3/OLMo-3-1025-7B-midtrain.py (commit
2510b634). Changes for the benchmark only: our token files instead of the data mix, random
init instead of the stage1 checkpoint, a few steps, no checkpoints. Attention backend and
step count come from the environment (MIDSPEED_ATTN, MIDSPEED_STEPS).

Run: torchrun --nproc-per-node=4 train_bench.py --save-folder DIR --data-root DIR_WITH_NPY
"""

import argparse
import glob
import os
from typing import List

from olmo_core.config import DType
from olmo_core.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.float8 import Float8Config
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.nn.transformer.config import TransformerActivationCheckpointingMode
from olmo_core.optim import LinearWithWarmup, OptimGroupOverride, SkipStepAdamWConfig
from olmo_core.script_utils import ExperimentConfig, main
from olmo_core.train import Duration, TrainerConfig
from olmo_core.train.callbacks import ConfigSaverCallback
from olmo_core.train.train_module import (
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)
from olmo_core.train.train_module.transformer.config import (
    TransformerActivationCheckpointingConfig,
)

SEQUENCE_LENGTH = 8192
GLOBAL_BATCH_SIZE = 2**21
LR = 0.00020712352850360292
SEED = 1337


def build_config(opts: argparse.Namespace, overrides: List[str]) -> ExperimentConfig:
    tokenizer_config = TokenizerConfig.dolma2()
    paths = sorted(glob.glob(f"{opts.data_root}/**/*.npy", recursive=True))
    if not paths:
        raise FileNotFoundError(f"no .npy token files under {opts.data_root}")

    model_config = TransformerConfig.olmo3_7B(
        vocab_size=tokenizer_config.padded_vocab_size(),
        attn_backend=AttentionBackendName(os.environ.get("MIDSPEED_ATTN", "flash_2")),
    )
    dataset_config = NumpyFSLDatasetConfig(
        paths=paths,
        tokenizer=tokenizer_config,
        sequence_length=SEQUENCE_LENGTH,
        work_dir=opts.work_dir,
    )
    data_loader_config = NumpyDataLoaderConfig(
        global_batch_size=GLOBAL_BATCH_SIZE, seed=SEED, num_workers=4
    )
    train_module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=2 * 8192,
        max_sequence_length=SEQUENCE_LENGTH,
        optim=SkipStepAdamWConfig(
            lr=LR,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
        ),
        scheduler=LinearWithWarmup(warmup=0, alpha_f=0.0),
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.blocks,
        ),
        ac_config=TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.selected_modules,
            modules=["blocks.*.feed_forward"],
        ),
        float8_config=Float8Config(enabled=False),
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
    )
    trainer_config = (
        TrainerConfig(
            save_folder=opts.save_folder,
            save_overwrite=True,
            max_duration=Duration.steps(int(os.environ.get("MIDSPEED_STEPS", "12"))),
            work_dir=opts.work_dir,
            no_checkpoints=True,
        )
        .with_callback("config_saver", ConfigSaverCallback())
    )
    return ExperimentConfig(
        model=model_config,
        dataset=dataset_config,
        data_loader=data_loader_config,
        train_module=train_module_config,
        trainer=trainer_config,
        init_seed=SEED,
    ).merge(overrides)


if __name__ == "__main__":
    main(build_config)
