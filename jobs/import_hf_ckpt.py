"""Make an OLMo-core checkpoint (weights only, no optimizer state) from an exported model.

The export of eval/prep.sbatch holds the float32 weights, so the conversion loses nothing,
with one exception: the export drops the 74 padding rows of the embedding and of the output
layer (vocabulary 100,278 of 100,352). No token uses these rows. They come from PAD_CKPT, an
OLMo-core checkpoint of a run with the same start and length. With CHECK, the export must
come from PAD_CKPT itself, and the result must equal it.

Run: python -I import_hf_ckpt.py EXPORT_DIR OUT_DIR PAD_CKPT_DIR [check]
"""

import sys

import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from olmo_core.data import TokenizerConfig
from olmo_core.distributed.checkpoint import load_model_and_optim_state, save_model_and_optim_state
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.hf.convert import convert_state_from_hf
from olmo_core.nn.transformer import TransformerConfig

PADDED_KEYS = {"embeddings.weight", "lm_head.w_out.weight"}


def main(export: str, out: str, pad_ckpt: str, check: bool) -> None:
    # flash-attn does not build on Isambard; the backend does not change the weights.
    config = TransformerConfig.olmo3_7B(
        vocab_size=TokenizerConfig.dolma2().padded_vocab_size(), attn_backend=AttentionBackendName.torch
    )
    model = config.build()
    load_model_and_optim_state(f"{pad_ckpt}/model_and_optim", model)
    state = model.state_dict()  # shares memory with the model
    exported = convert_state_from_hf(AutoConfig.from_pretrained(export), load_file(f"{export}/model.safetensors"))
    if exported.keys() != state.keys():
        raise SystemExit(f"keys differ: {sorted(exported.keys() ^ state.keys())[:10]}")
    worst = 0.0
    # One tensor at a time, in place: more copies of the model do not fit in the 115 GB of a 1-GPU job.
    for key in list(exported):
        value = exported.pop(key)
        target = state[key][: value.shape[0]] if key in PADDED_KEYS else state[key]
        if value.shape != target.shape:
            raise SystemExit(f"{key}: shape {tuple(value.shape)}, expected {tuple(target.shape)}")
        if check:
            worst = max(worst, float((value.float() - target.float()).abs().max()))
        target.copy_(value)
    if check:
        print(f"largest difference from {pad_ckpt}: {worst:.3e}", flush=True)
        if worst != 0.0:
            raise SystemExit("the imported weights differ from the checkpoint")
    save_model_and_optim_state(f"{out}/model_and_optim", model, save_overwrite=True)
    print(f"saved {out}/model_and_optim", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main(sys.argv[1], sys.argv[2], sys.argv[3], len(sys.argv) > 4)
