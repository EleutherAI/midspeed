"""Forward-pass speed of the 7B model in bf16 at 8,192 tokens on one GPU (for the probe scores).

Run: python -I forward_bench.py MODEL_DIR
"""

import sys
import time

import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()
x = torch.randint(0, 100000, (1, 8192), device="cuda")
with torch.inference_mode():
    for _ in range(2):
        model(x, output_hidden_states=True)
    torch.cuda.synchronize()
    t, n = time.perf_counter(), 10
    for _ in range(n):
        model(x, output_hidden_states=True)
    torch.cuda.synchronize()
dt = (time.perf_counter() - t) / n
print(f"forward bf16, 1 x 8192: {dt:.3f} s/step, {8192 / dt:,.0f} tokens/s/GPU, "
      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
