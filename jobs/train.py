"""The official OLMo-3 7B midtraining recipe on a midspeed pool.

Copied from OLMo-core's src/scripts/official/OLMo3/OLMo-3-1025-7B-midtrain.py (commit
2510b634). Changes: our token files instead of the data mix, the stage1 checkpoint from a
local copy instead of the HF bucket, and the budget from MIDSPEED_TOKENS (default 10B)
or MIDSPEED_STEPS (for smoke tests). MIDSPEED_HARD_STOP_STEPS stops a run early and keeps
the learning rate schedule of the full budget, so a later job can continue the run.
Everything else is the official recipe. The trainer
resumes from the newest checkpoint in --save-folder.

Run: torchrun ... train.py --name NAME --save-folder DIR --data-root POOL --load-path CKPT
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
from olmo_core.script_utils import ExperimentConfig, get_cli_parser, main
from olmo_core.train import Duration, TrainerConfig
from olmo_core.train.callbacks import CheckpointerCallback, ConfigSaverCallback
from olmo_core.train.common import LoadStrategy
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

    mask_root = os.environ.get("MIDSPEED_LABEL_MASK_ROOT")
    label_mask_paths = None
    if mask_root:
        data_root = os.path.abspath(opts.data_root)
        label_mask_paths = [os.path.join(mask_root, os.path.relpath(p, data_root)) for p in paths]
        missing = [p for p in label_mask_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                f"missing {len(missing)} label mask files under {mask_root}, e.g. {missing[0]}"
            )

    model_config = TransformerConfig.olmo3_7B(
        vocab_size=tokenizer_config.padded_vocab_size(),
        attn_backend=AttentionBackendName(os.environ.get("MIDSPEED_ATTN", "flash_2")),
    )
    dataset_config = NumpyFSLDatasetConfig(
        paths=paths,
        label_mask_paths=label_mask_paths,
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
    steps = os.environ.get("MIDSPEED_STEPS")
    duration = (
        Duration.steps(int(steps))
        if steps
        else Duration.tokens(int(float(os.environ.get("MIDSPEED_TOKENS", "10e9"))))
    )
    hard_stop = os.environ.get("MIDSPEED_HARD_STOP_STEPS")
    # OLMo-core applies load_trainer_state to a checkpoint in the save folder too. With the
    # official False, a resumed job keeps the weights but restarts at step 0 (job 9138318).
    resume = bool(glob.glob(f"{opts.save_folder}/step*"))
    trainer_config = (
        TrainerConfig(
            save_folder=opts.save_folder,
            save_overwrite=True,
            load_path=opts.load_path,
            load_strategy=LoadStrategy.always,
            load_trainer_state=resume,
            load_optim_state=True,
            max_duration=duration,
            hard_stop=Duration.steps(int(hard_stop)) if hard_stop else None,
            work_dir=opts.work_dir,
        )
        .with_callback("config_saver", ConfigSaverCallback())
        .with_callback(
            "checkpointer",
            CheckpointerCallback(
                save_interval=int(os.environ.get("MIDSPEED_SAVE_INTERVAL", "800")),  # step 2400 is the 5B-token mark (2400 * 2^21 tokens)
                ephemeral_save_interval=int(os.environ.get("MIDSPEED_EPHEMERAL", "100")),
                save_async=False,
            ),
        )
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
    parser = get_cli_parser()
    parser.add_argument("--load-path", required=True, help="OLMo-core checkpoint to start from")
    main(build_config, parser)
