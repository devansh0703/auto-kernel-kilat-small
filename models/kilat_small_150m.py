"""
Kilat-Small 150M model wrapper for AutoKernel profiling.

Checkpoint: AiRukua/kilat-small-150M (Dec 2 2026, Apache 2.0)
Architecture: macro_synergy hybrid (global exponential decay + latent MLA
+ DeepSeekMoE), 151.5M params total / 66.5M active per token.

profile.py instantiates the class with no arguments, so KilatSmall loads
the Hub checkpoint in __init__.
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

MODEL_ID = "AiRukua/kilat-small-150M"


class KilatSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, config=self.config,
        )

    def forward(self, input_ids, **kwargs):
        return self.model(input_ids=input_ids, **kwargs)


if __name__ == "__main__":
    m = KilatSmall()
    c = m.config
    print(f"Model: {type(m.model).__name__}")
    print(f"{c.n_layer} layers, {c.n_embd} hidden, {c.n_head} heads, ffn={c.ffn_mode}")
    print(f"Total parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")
