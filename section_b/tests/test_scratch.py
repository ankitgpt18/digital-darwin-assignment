"""Unit tests for section_b/scratch.py LoRALinear."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

SECTION_B_DIR = Path(__file__).resolve().parent.parent
if str(SECTION_B_DIR) not in sys.path:
    sys.path.insert(0, str(SECTION_B_DIR))

from scratch import LoRALinear


def test_scratch_line_limit() -> None:
    lines = (SECTION_B_DIR / "scratch.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 50, f"scratch.py has {len(lines)} lines (max 50 allowed)"


def test_lora_shapes_freeze_and_init() -> None:
    base = nn.Linear(16, 8, bias=True)
    layer = LoRALinear(base, r=4, alpha=8)
    assert layer.base.weight.requires_grad is False
    assert layer.base.bias.requires_grad is False
    assert layer.lora_A.shape == (4, 16)
    assert layer.lora_B.shape == (8, 4)
    assert layer.lora_A.requires_grad is True
    assert layer.lora_B.requires_grad is True
    assert torch.count_nonzero(layer.lora_A).item() > 0
    assert torch.allclose(layer.lora_B, torch.zeros_like(layer.lora_B))

    x = torch.randn(3, 16)
    assert torch.allclose(layer(x), base(x), atol=1e-7)


def test_lora_forward_merge_unmerge_and_no_double_merge() -> None:
    torch.manual_seed(0)
    base = nn.Linear(32, 24, bias=True)
    layer = LoRALinear(base, r=8, alpha=16)
    with torch.no_grad():
        layer.lora_B.normal_(0.0, 0.2)

    x = torch.randn(5, 7, 32)
    out_unmerged = layer(x).clone()
    assert not torch.allclose(out_unmerged, base(x), atol=1e-4)

    # Merge and verify identical output within 1e-5
    layer.merge()
    assert layer.merged is True
    out_merged = layer(x)
    assert torch.max(torch.abs(out_merged - out_unmerged)).item() < 1e-5

    # Calling merge() again must NOT add update twice
    layer.merge()
    out_double_merge = layer(x)
    assert torch.max(torch.abs(out_double_merge - out_unmerged)).item() < 1e-5

    # Unmerge and verify restoration
    layer.unmerge()
    assert layer.merged is False
    out_restored = layer(x)
    assert torch.max(torch.abs(out_restored - out_unmerged)).item() < 1e-5

    # Calling unmerge() again must NOT subtract twice
    layer.unmerge()
    assert torch.max(torch.abs(layer(x) - out_unmerged)).item() < 1e-5


def test_lora_gradient_flow() -> None:
    base = nn.Linear(12, 6, bias=False)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(4, 12)
    loss = layer(x).pow(2).sum()
    loss.backward()
    assert layer.base.weight.grad is None
    assert layer.lora_B.grad is not None
    assert torch.count_nonzero(layer.lora_B.grad).item() > 0
