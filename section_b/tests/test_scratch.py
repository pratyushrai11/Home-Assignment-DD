"""Tests for section_b/scratch.py::LoRALinear.   Run:  pytest -q tests/"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scratch import LoRALinear  # noqa: E402


def make(in_f=16, out_f=12, r=4, alpha=8, bias=True, seed=0):
    torch.manual_seed(seed)
    return LoRALinear(nn.Linear(in_f, out_f, bias=bias), r=r, alpha=alpha)


def randomise_B(layer):
    with torch.no_grad():
        layer.lora_B.normal_()


def test_shapes_and_init():
    layer = make()
    assert layer.lora_A.shape == (4, 16)
    assert layer.lora_B.shape == (12, 4)
    assert torch.count_nonzero(layer.lora_B) == 0
    assert layer.lora_A.abs().sum() > 0  # random, not zero


def test_starts_equal_to_base():
    layer = make()
    x = torch.randn(5, 16)
    assert torch.allclose(layer(x), layer.base(x))


def test_only_adapter_is_trainable():
    layer = make()
    names = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert names == {"lora_A", "lora_B"}
    assert not layer.base.weight.requires_grad and not layer.base.bias.requires_grad


def test_forward_formula():
    layer = make(r=4, alpha=8)
    randomise_B(layer)
    x = torch.randn(3, 7, 16)  # extra batch dims must work
    expected = layer.base(x) + (8 / 4) * x @ layer.lora_A.T @ layer.lora_B.T
    assert torch.allclose(layer(x), expected, atol=1e-6)


@pytest.mark.parametrize("bias", [True, False])
def test_merge_unmerge_roundtrip(bias):
    layer = make(bias=bias)
    randomise_B(layer)
    x = torch.randn(10, 16)
    w0 = layer.base.weight.clone()
    y0 = layer(x)
    layer.merge()
    assert torch.allclose(layer(x), y0, atol=1e-5)  # no double counting
    assert not torch.allclose(layer.base.weight, w0)
    layer.merge()  # idempotent
    assert torch.allclose(layer(x), y0, atol=1e-5)
    layer.unmerge()
    assert torch.allclose(layer(x), y0, atol=1e-5)
    assert torch.allclose(layer.base.weight, w0, atol=1e-6)
    layer.unmerge()  # idempotent
    assert torch.allclose(layer.base.weight, w0, atol=1e-6)


def test_merged_weight_equals_explicit_update():
    layer = make(r=2, alpha=16)
    randomise_B(layer)
    w0 = layer.base.weight.clone()
    layer.merge()
    assert torch.allclose(layer.base.weight, w0 + 8 * layer.lora_B @ layer.lora_A, atol=1e-5)


def test_gradients_flow_to_adapter_only():
    layer = make()
    randomise_B(layer)
    layer(torch.randn(4, 16)).pow(2).sum().backward()
    assert layer.lora_A.grad is not None and layer.lora_B.grad is not None
    assert layer.base.weight.grad is None


def test_training_step_changes_output():
    layer = make()
    opt = torch.optim.SGD([layer.lora_A, layer.lora_B], lr=0.1)
    x, target = torch.randn(8, 16), torch.randn(8, 12)
    before = nn.functional.mse_loss(layer(x), target).item()
    for _ in range(20):
        opt.zero_grad()
        nn.functional.mse_loss(layer(x), target).backward()
        opt.step()
    assert nn.functional.mse_loss(layer(x), target).item() < before


def test_rank_one_and_dtype_device_follow_base():
    base = nn.Linear(8, 8).double()
    layer = LoRALinear(base, r=1, alpha=1)
    assert layer.lora_A.dtype == torch.float64 and layer.lora_B.dtype == torch.float64
    assert layer(torch.randn(2, 8, dtype=torch.float64)).shape == (2, 8)


def test_invalid_rank():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), r=0, alpha=1)
