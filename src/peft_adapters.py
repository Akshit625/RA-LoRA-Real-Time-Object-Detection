"""Lightweight PEFT adapters for Ultralytics/PyTorch detection models.

The adapters are initialized as no-ops, so adding them does not change the
base YOLO prediction until adapter weights are trained or loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class AdapterConfig:
    method: str
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    quantized: bool = False

    @property
    def scaling(self) -> float:
        return self.alpha / max(self.rank, 1)


class LoRAConv2d(nn.Module):
    """LoRA wrapper for a standard (non-grouped) convolution."""

    def __init__(self, base: nn.Conv2d, config: AdapterConfig):
        super().__init__()
        self.base = base
        self.rank = config.rank
        self.scaling = config.scaling
        self.dropout = nn.Dropout2d(config.dropout) if config.dropout else nn.Identity()
        self.lora_a = nn.Conv2d(
            base.in_channels,
            self.rank,
            base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
        )
        self.lora_b = nn.Conv2d(self.rank, base.out_channels, 1)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        if self.lora_a.bias is not None:
            nn.init.zeros_(self.lora_a.bias)
        if self.lora_b.bias is not None:
            nn.init.zeros_(self.lora_b.bias)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.dropout(self.lora_a(x))) * self.scaling


class LoRALinear(nn.Module):
    """LoRA wrapper for a standard linear layer."""

    def __init__(self, base: nn.Linear, config: AdapterConfig):
        super().__init__()
        self.base = base
        self.rank = config.rank
        self.scaling = config.scaling
        self.dropout = nn.Dropout(config.dropout) if config.dropout else nn.Identity()
        self.lora_a = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.dropout(self.lora_a(x))) * self.scaling


class AdaLoRAConv2d(LoRAConv2d):
    """LoRA convolution with an adaptive rank mask."""

    def __init__(self, base: nn.Conv2d, config: AdapterConfig):
        super().__init__(base, config)
        self.register_buffer("rank_mask", torch.ones(config.rank))

    def forward(self, x):
        low_rank = self.lora_a(x) * self.rank_mask.view(1, -1, 1, 1)
        return self.base(x) + self.lora_b(self.dropout(low_rank)) * self.scaling


def _replace_child(parent: nn.Module, name: str, child: nn.Module, config: AdapterConfig) -> bool:
    if isinstance(child, (LoRAConv2d, LoRALinear, AdaLoRAConv2d)):
        return False
    if isinstance(child, nn.Conv2d) and child.groups == 1 and child.kernel_size != (1, 1):
        wrapper = AdaLoRAConv2d(child, config) if config.method == "AdaLoRA" else LoRAConv2d(child, config)
    elif isinstance(child, nn.Linear):
        wrapper = LoRALinear(child, config)
    else:
        return False
    setattr(parent, name, wrapper)
    return True


def configure_model(model: nn.Module, method: str, rank: int = 8) -> dict[str, object]:
    """Inject zero-initialized adapters into eligible YOLO layers."""
    if method == "Full Fine-Tuning":
        return {"method": method, "layers": 0, "rank": 0, "status": "base model"}
    if method not in {"LoRA", "QLoRA", "AdaLoRA"}:
        return {"method": method, "layers": 0, "rank": rank, "status": "unsupported"}
    config = AdapterConfig(method=method, rank=max(1, int(rank)), quantized=method == "QLoRA")
    count = 0
    # Snapshot before replacing children; iterating a live module tree would
    # also visit the wrappers being added and recurse indefinitely.
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if _replace_child(parent, name, child, config):
                count += 1
    status = "QLoRA adapter-ready (4-bit backend optional)" if method == "QLoRA" else "adapter-ready"
    return {"method": method, "layers": count, "rank": config.rank, "status": status}


def adapter_parameters(model: nn.Module):
    """Return only adapter parameters for PEFT training."""
    return [p for n, p in model.named_parameters() if "lora_" in n]


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.state_dict().items() if "lora_" in n or "rank_mask" in n}


def load_adapter_state(model: nn.Module, path: str) -> int:
    """Load an adapter-only checkpoint and return the number of tensors loaded."""
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("adapter_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    result = model.load_state_dict(state, strict=False)
    return len(state) - len(result.unexpected_keys)
