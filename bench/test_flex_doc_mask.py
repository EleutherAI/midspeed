"""Check jobs/flex_doc_mask.patch: intra-document masking with the flex attention backend.

A small model reads 2 packed sequences that hold 4 documents. With the document lengths,
the logits of each document must equal the logits of the same document alone (the mask hides
the other documents, and RoPE positions restart in each document). Without the document
lengths, a later document must differ, so the check can fail.

Run on a GPU: python -I test_flex_doc_mask.py
"""

import torch
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.rope import YaRNRoPEScalingConfig
from olmo_core.nn.transformer import TransformerConfig

DOC_LENS = [[384, 640, 1024], [2048, 0, 0]]


def main() -> None:
    torch.manual_seed(0)
    config = TransformerConfig.olmo2_14M(vocab_size=1024, attn_backend=AttentionBackendName.flex).with_rope_scaling(
        YaRNRoPEScalingConfig(factor=8, beta_fast=32, beta_slow=1, old_context_len=512)
    )
    model = config.build(init_device="cuda").eval()
    model.init_weights()
    ids = torch.randint(0, 1024, (2, 2048), device="cuda")

    def logits(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        with torch.no_grad():
            out = model(x, **kwargs)
        return (out.logits if hasattr(out, "logits") else out).float()

    doc_lens = torch.tensor(DOC_LENS, device="cuda")
    masked = logits(ids, doc_lens=doc_lens, max_doc_lens=[max(row) for row in DOC_LENS])
    plain = logits(ids)
    worst = 0.0
    for b, row in enumerate(DOC_LENS):
        lo = 0
        for n in filter(None, row):
            alone = logits(ids[b : b + 1, lo : lo + n])[0]
            error = (masked[b, lo : lo + n] - alone).abs().max().item()
            leak = (plain[b, lo : lo + n] - alone).abs().max().item()
            print(f"sequence {b}, document at {lo} ({n} tokens): masked error {error:.2e}, unmasked error {leak:.2e}")
            worst = max(worst, error)
            if lo > 0 and leak < 1e-2:
                raise AssertionError("the unmasked model does not see the earlier documents: the check is blind")
            lo += n
    scale = plain.abs().max().item()
    if worst > 1e-3 * scale:
        raise AssertionError(f"masked logits differ from single-document logits: {worst:.2e} (scale {scale:.2e})")
    print(f"PASS: largest error {worst:.2e}, logit scale {scale:.2e}")


if __name__ == "__main__":
    main()
