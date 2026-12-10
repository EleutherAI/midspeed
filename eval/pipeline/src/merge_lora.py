"""Merge a LoRA adapter into its base model and save full weights, so vLLM can load
the result as a checkpoint folder. Needs peft (not in env/gen.txt); runs on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="folder with adapter_config.json")
    parser.add_argument("base", help="the exact base the adapter was trained on: "
                                     "local folder or Hub ID")
    parser.add_argument("output", type=Path, help="new folder for the merged model")
    parser.add_argument("--revision", help="Hub revision of the base")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        args.base, revision=args.revision, dtype=torch.bfloat16)
    # merge_and_unload adds each LoRA update (scaled B @ A) into its weight matrix
    # and returns a plain model without adapter layers.
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    model.save_pretrained(args.output)
    # The base's tokenizer, so the folder loads on its own; the config can still
    # take its chat template from another tokenizer.
    AutoTokenizer.from_pretrained(args.base, revision=args.revision).save_pretrained(args.output)
    print(f"merged {args.adapter} into {args.base}: {args.output}")


if __name__ == "__main__":
    main()
