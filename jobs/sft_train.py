"""The official OLMo-3 7B SFT recipe on a midspeed SFT pool.

Copied from OLMo-core's src/scripts/train/sft/Olmo-3-7B-SFT.py (commit 2510b634): learning
rate 8e-5 with 3% warmup and a linear slope to 0, no weight decay, 2^20 tokens per step,
whole conversations packed into sequences, intra-document masking, loss on the assistant
tokens only. Changes: no optimizer state from the start checkpoint (the official run loads
it; our filtered 10B start models are exports without it, see import_hf_ckpt.py), sequences of 8,192
tokens without YaRN RoPE scaling (the official run uses 16,384 tokens and YaRN, because it
starts after the long-context stage; our start models have a context of 8,192), our token
files, a start checkpoint from a local folder, the budget from MIDSPEED_SFT_TOKENS (the
official run trains 3 epochs of the full Dolci set), 32 GH200 instead of 8 H100, and flex
attention with jobs/flex_doc_mask.patch (flash-attn does not build on Isambard).
MIDSPEED_STEPS sets the budget in steps, for smoke tests. The trainer resumes from the
newest checkpoint in --save-folder.

Run: torchrun ... sft_train.py --name NAME --save-folder DIR --data-root SFT_POOL --load-path CKPT
"""

import argparse
import glob
import os

from olmo_core.config import DType
from olmo_core.data import (
    NumpyDataLoaderConfig,
    NumpyPackedFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.data.types import LongDocStrategy
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.nn.transformer.config import TransformerActivationCheckpointingMode
from olmo_core.optim import LinearWithWarmup, SkipStepAdamWConfig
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
GLOBAL_BATCH_SIZE = 2**20
SEED = 33333
DATA_SEED = 34521


def build_config(opts: argparse.Namespace, overrides: list[str]) -> ExperimentConfig:
    tokenizer_config = TokenizerConfig.dolma2()
    model_config = TransformerConfig.olmo3_7B(
        vocab_size=tokenizer_config.padded_vocab_size(),
        attn_backend=AttentionBackendName(os.environ.get("MIDSPEED_ATTN", "flex")),
    )
    dataset_config = NumpyPackedFSLDatasetConfig(
        tokenizer=tokenizer_config,
        work_dir=opts.work_dir,
        paths=[f"{opts.data_root}/token_ids_part_*.npy"],
        expand_glob=True,
        label_mask_paths=[f"{opts.data_root}/labels_mask_*.npy"],
        generate_doc_lengths=True,
        long_doc_strategy=LongDocStrategy.truncate,
        sequence_length=SEQUENCE_LENGTH,
    )
    data_loader_config = NumpyDataLoaderConfig(global_batch_size=GLOBAL_BATCH_SIZE, seed=DATA_SEED, num_workers=4)
    train_module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=2 * SEQUENCE_LENGTH,
        max_sequence_length=SEQUENCE_LENGTH,
        z_loss_multiplier=None,
        compile_model=True,
        optim=SkipStepAdamWConfig(lr=8e-05, weight_decay=0.0, betas=(0.9, 0.95), compile=False),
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
        scheduler=LinearWithWarmup(warmup_fraction=0.03, alpha_f=0.0),
        max_grad_norm=1.0,
    )
    steps = os.environ.get("MIDSPEED_STEPS")
    duration = Duration.steps(int(steps)) if steps else Duration.tokens(int(float(os.environ["MIDSPEED_SFT_TOKENS"])))
    # OLMo-core applies load_trainer_state to a checkpoint in the save folder too. With
    # False, a resumed job keeps the weights but restarts at step 0 (job 9138318).
    resume = bool(glob.glob(f"{opts.save_folder}/step*"))
    trainer_config = (
        TrainerConfig(
            save_folder=opts.save_folder,
            save_overwrite=True,
            load_path=opts.load_path,
            load_strategy=LoadStrategy.always,
            load_trainer_state=resume,
            # A resumed job needs the optimizer state of its own checkpoint.
            load_optim_state=resume,
            max_duration=duration,
            metrics_collect_interval=10,
            work_dir=opts.work_dir,
        )
        .with_callback("config_saver", ConfigSaverCallback())
        .with_callback(
            "checkpointer",
            CheckpointerCallback(
                save_interval=100_000,  # only the final checkpoint stays
                ephemeral_save_interval=int(os.environ.get("MIDSPEED_EPHEMERAL", "200")),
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
