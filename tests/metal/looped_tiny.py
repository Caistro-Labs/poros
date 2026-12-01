"""The tiny looped decoder (tests/moe/inkling2_tiny.py: 6 layers, layers 2-3 run three times) for
the Mac path's tests, and the reference the Mac path is held to.

The checkpoint is the family's own model saved as it is: bf16, its official fp32 modules in fp32,
under its own parameter names. The reference is that checkpoint loaded by the family's own class,
run resident through the family's own visits (``poros.moe.inkling2.visits.install_visits`` with no
block manager), with nothing of the Mac path in it but the NF4 round trip each expert's matrices
take. Its experts are the family's expert loop written out with the expert LoRA at each
projection. Its logits are the family's own head and softcap; the loss is the trainer's.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from poros.metal.tiny import _decoded
from tests.moe import inkling2_tiny as tiny

FACTORS = ("lora_A_gate_up", "lora_B_gate_up", "lora_A_down", "lora_B_down")
VOCAB = tiny.VOCAB
SEQ = 16
KIND = "inkling2_loop_text"


def write_checkpoint(path: Path, seed: int = 0) -> Path:
    """The family's model as ``save_pretrained`` writes it: bf16, fp32 where the family keeps it."""
    tiny.model(torch.bfloat16, seed=seed).save_pretrained(path)
    return path


def write_released_pair(root: Path) -> tuple[Path, Path]:
    """The tiny model in the released layout (its names, NVFP4 experts and MXFP8 on the last
    layer, a vision tensor: ``inkling2_tiny.write_released``), and the same model as the family's
    own conversion reads it (``codec.convert_state_dict``: experts decoded to bf16), saved under
    the decoder's names. Returns (released, decoded)."""
    from poros.moe.inkling2 import codec
    from poros.moe.inkling2.modeling import Inkling2LoopForCausalLM, cast

    (root / "source").mkdir()
    tensors = tiny.write_released(root / "source")
    cfg = tiny.config()
    state = codec.convert_state_dict(tensors.__getitem__, sorted(tensors),
                                     unpadded_vocab_size=cfg.unpadded_vocab_size)
    decoded = cast(Inkling2LoopForCausalLM(cfg), torch.bfloat16)
    decoded.load_state_dict(state)
    decoded.save_pretrained(root / "decoded")
    return root / "source", root / "decoded"


class LoopedExperts(nn.Module):
    """``modeling.Experts.forward`` as the family writes it, on each expert's NF4 round trip, with
    ``poros.moe``'s expert LoRA at each projection: ``(x @ Aᵀ @ Bᵀ) * scaling`` in the adapter's
    dtype, back in ``x``'s, added to the base product."""

    def __init__(self, fused: nn.Module, factors: dict[str, torch.Tensor], scaling: float):
        super().__init__()
        self.act_fn, self.scaling = fused.act_fn, scaling
        self.gate_up_proj = nn.Parameter(_decoded(fused.gate_up_proj.data), requires_grad=False)
        self.down_proj = nn.Parameter(_decoded(fused.down_proj.data), requires_grad=False)
        self.factors = nn.ParameterDict(
            {f: nn.Parameter(factors[f].detach().clone()) for f in FACTORS})

    def _lora(self, x, a, b, e):
        a, b = self.factors[a][e], self.factors[b][e]
        return (x.to(a.dtype) @ a.mT @ b.mT).to(x.dtype) * self.scaling

    def forward(self, hidden, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden, dtype=torch.float32)
        for expert in torch.unique(top_k_index).tolist():
            slot, token = torch.where(top_k_index.T == expert)
            x = hidden[token]
            gate_up = F.linear(x, self.gate_up_proj[expert])
            gate_up = gate_up + self._lora(x, "lora_A_gate_up", "lora_B_gate_up", expert)
            gate, up = gate_up.chunk(2, dim=-1)
            y = self.act_fn(gate, up)
            y = F.linear(y, self.down_proj[expert]) + self._lora(
                y, "lora_A_down", "lora_B_down", expert)
            y = y * top_k_weights[token, slot, None]
            out.index_add_(0, token, y.to(out.dtype))
        return out.to(hidden.dtype)


def reference(source: Path, lora: dict[str, nn.Parameter], scaling: float):
    """The resident reference: returns the model and, per adapter parameter's name, the parameter
    holding its reference gradient. Its attention adapters are the family's own
    (``poros_attach_attention_adapters``, what its CUDA route trains), holding the Mac's values."""
    from poros.moe.inkling2.modeling import Inkling2LoopForCausalLM
    from poros.moe.inkling2.visits import install_visits

    model = Inkling2LoopForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
    for param in model.parameters():
        param.requires_grad_(False)
    pairs = {}
    for index, layer in enumerate(model.model.layers):
        name = f"model.layers.{index}.mlp"
        layer.mlp.experts = LoopedExperts(
            layer.mlp.experts, {f: lora[f"{name}.adapter.{f}"] for f in FACTORS}, scaling)
        pairs.update({f"{name}.adapter.{f}": layer.mlp.experts.factors[f] for f in FACTORS})
    rank = next(p for n, p in lora.items() if n.endswith("lora_A_gate_up")).shape[1]
    model.poros_attach_attention_adapters(rank, round(scaling * rank), 0.0, 0)
    for name, param in model.named_parameters():
        if param.requires_grad and name.endswith((".lora_A", ".lora_B")):
            with torch.no_grad():
                param.copy_(lora[name])
            pairs[name] = param
    install_visits(model)
    return model.train(), pairs


def ids(rows: int = 2, seed: int = 3) -> torch.Tensor:
    return torch.randint(0, VOCAB, (rows, SEQ), generator=torch.Generator().manual_seed(seed))


def batch(padded=None, rows: int = 2) -> dict:
    tokens = ids(rows)
    out = {"input_ids": tokens, "labels": tokens.clone()}
    if padded:
        real = torch.arange(SEQ) < 9 if padded == "right" else torch.arange(SEQ) >= 7
        mask = real.long().unsqueeze(0).expand_as(tokens)
        out.update(attention_mask=mask, labels=tokens.masked_fill(mask == 0, -100))
    return out
