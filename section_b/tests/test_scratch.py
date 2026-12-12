"""Tests for section_b/scratch.py::LoRALinear."""
import copy
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratch import LoRALinear  # noqa: E402


def make(in_f=16, out_f=12, r=4, alpha=8, bias=True, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    base = nn.Linear(in_f, out_f, bias=bias).to(dtype)
    return base, LoRALinear(base, r, alpha)


def randomize_b(layer):
    with torch.no_grad():
        layer.lora_B.normal_()


def test_shapes_init_and_frozen_base():
    base, layer = make()
    assert layer.lora_A.shape == (4, 16) and layer.lora_B.shape == (12, 4)
    assert torch.count_nonzero(layer.lora_B) == 0 and layer.lora_A.abs().sum() > 0
    assert not base.weight.requires_grad and not base.bias.requires_grad
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}
    assert layer.scaling == 2.0


def test_starts_identical_to_base():
    base, layer = make()
    x = torch.randn(3, 16)
    assert torch.allclose(layer(x), base(x))


@pytest.mark.parametrize("shape", [(5, 16), (2, 7, 16), (16,)])
def test_forward_formula(shape):
    base, layer = make()
    randomize_b(layer)
    x = torch.randn(*shape)
    expected = base(x) + (8 / 4) * x @ layer.lora_A.T @ layer.lora_B.T
    assert torch.allclose(layer(x), expected, atol=1e-6)


@pytest.mark.parametrize("bias", [True, False])
def test_merge_unmerge_same_output_and_no_double_add(bias):
    base, layer = make(bias=bias)
    randomize_b(layer)
    w0 = base.weight.clone()
    x = torch.randn(4, 16)
    y0 = layer(x)
    layer.merge()
    assert torch.allclose(layer(x), y0, atol=1e-5)
    assert torch.allclose(base.weight, w0 + 2.0 * layer.lora_B @ layer.lora_A, atol=1e-6)
    layer.merge()                                    # second merge is a no-op
    assert torch.allclose(layer(x), y0, atol=1e-5)
    layer.unmerge()
    assert torch.allclose(layer(x), y0, atol=1e-5)
    assert torch.allclose(base.weight, w0, atol=1e-6)
    layer.unmerge()                                  # second unmerge is a no-op
    assert torch.allclose(base.weight, w0, atol=1e-6)


def test_merged_base_alone_matches():
    base, layer = make()
    randomize_b(layer)
    x = torch.randn(4, 16)
    y0 = layer(x)
    layer.merge()
    assert torch.allclose(copy.deepcopy(base)(x), y0, atol=1e-5)  # the merged plain Linear can be exported


def test_gradients_only_reach_adapter():
    base, layer = make()
    x = torch.randn(8, 16)
    layer(x).pow(2).sum().backward()
    assert base.weight.grad is None and base.bias.grad is None
    assert layer.lora_B.grad is not None and layer.lora_B.grad.abs().sum() > 0
    assert torch.count_nonzero(layer.lora_A.grad) == 0   # B = 0 at the start, so dL/dA = 0


def test_training_step_changes_output():
    base, layer = make()
    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    x, y = torch.randn(32, 16), torch.randn(32, 12)
    loss0 = nn.functional.mse_loss(layer(x), y)
    for _ in range(20):
        opt.zero_grad()
        nn.functional.mse_loss(layer(x), y).backward()
        opt.step()
    assert nn.functional.mse_loss(layer(x), y) < loss0


def test_dtype_and_device_follow_base():
    _, layer = make(dtype=torch.float64)
    assert layer.lora_A.dtype == torch.float64 and layer.lora_B.dtype == torch.float64


def test_rejects_bad_args():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), 0, 8)
    with pytest.raises(ValueError):
        LoRALinear(nn.Conv1d(4, 4, 1), 2, 8)


def test_file_is_at_most_50_lines():
    n = len((Path(__file__).resolve().parent.parent / "scratch.py").read_text().splitlines())
    assert n <= 50, n
