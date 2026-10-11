# SPDX-License-Identifier: Apache-2.0

import sys
import types

import pytest
import torch

import areal.engine.megatron_utils.mindspeed_gdn_patch as gdn_patch
from areal.engine.megatron_utils.mindspeed_gdn_patch import (
    ensure_mindspeed_gdn_conv1d,
    has_mindspeed_gdn_conv1d,
    has_mindspeed_gdn_model_classes,
    wrap_gdn_mixed_precision,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wrap_gdn_mixed_precision_preserves_fp32_parameters(monkeypatch, dtype):
    """Only decay/norm stay FP32, without rounding values or replacing params."""

    class GDN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.A_log = torch.nn.Parameter(torch.tensor([0.123456789]))
            self.dt_bias = torch.nn.Parameter(torch.tensor([0.123456789]))
            self.out_norm = torch.nn.Linear(1, 1, bias=False)
            self.out_norm.weight.data.fill_(0.968505859375)

    model = torch.nn.Sequential(GDN(), torch.nn.Linear(1, 1))
    params = [model[0].A_log, model[0].out_norm.weight]
    original = [param.detach().clone() for param in params]
    gdn_module = types.ModuleType("megatron.core.ssm.gated_delta_net")
    gdn_module.GatedDeltaNet = GDN
    wrapper_module = types.ModuleType("megatron.core.transformer.module")

    def wrapper(config, module):
        return torch.nn.Sequential(module.to(config.dtype))

    wrapper_module.Float16Module = wrapper
    monkeypatch.setitem(sys.modules, gdn_module.__name__, gdn_module)
    monkeypatch.setitem(sys.modules, wrapper_module.__name__, wrapper_module)

    wrapped = wrap_gdn_mixed_precision(types.SimpleNamespace(dtype=dtype), model)

    assert wrapped[0] is model
    assert model[0].A_log is params[0] and model[0].out_norm.weight is params[1]
    for param, value in zip(params, original):
        assert param.dtype == torch.float32
        torch.testing.assert_close(param, value, rtol=0, atol=0)
    assert model[0].dt_bias.dtype == dtype
    assert model[1].weight.dtype == dtype


def test_ensure_mindspeed_gdn_conv1d_binds_selected_backend(monkeypatch):
    original_conv = object()
    npu_conv = object()
    modules = {
        "megatron.core.ssm.gated_delta_net": types.SimpleNamespace(
            causal_conv1d=original_conv
        ),
        "mindspeed.core.ssm.gated_delta_net": types.SimpleNamespace(),
        "mindspeed.core.ssm.gdn_backend": types.SimpleNamespace(
            load_gdn_operators=lambda: types.SimpleNamespace(causal_conv1d=npu_conv)
        ),
    }
    monkeypatch.setattr(gdn_patch.importlib, "import_module", modules.__getitem__)

    assert ensure_mindspeed_gdn_conv1d()
    assert modules["megatron.core.ssm.gated_delta_net"].causal_conv1d is npu_conv
    assert modules["mindspeed.core.ssm.gated_delta_net"].causal_conv1d is npu_conv


def test_ensure_mindspeed_gdn_conv1d_is_idempotent(monkeypatch):
    npu_conv = object()
    modules = {
        "megatron.core.ssm.gated_delta_net": types.SimpleNamespace(),
        "mindspeed.core.ssm.gated_delta_net": types.SimpleNamespace(),
        "mindspeed.core.ssm.gdn_backend": types.SimpleNamespace(
            load_gdn_operators=lambda: types.SimpleNamespace(causal_conv1d=npu_conv)
        ),
    }
    monkeypatch.setattr(gdn_patch.importlib, "import_module", modules.__getitem__)

    assert ensure_mindspeed_gdn_conv1d()
    assert ensure_mindspeed_gdn_conv1d()
    assert modules["megatron.core.ssm.gated_delta_net"].causal_conv1d is npu_conv
    assert modules["mindspeed.core.ssm.gated_delta_net"].causal_conv1d is npu_conv


def test_ensure_mindspeed_gdn_conv1d_requires_selected_backend(monkeypatch):
    modules = {
        "megatron.core.ssm.gated_delta_net": types.SimpleNamespace(),
        "mindspeed.core.ssm.gated_delta_net": types.SimpleNamespace(),
    }

    def import_module(name):
        if name not in modules:
            raise ImportError(name)
        return modules[name]

    monkeypatch.setattr(gdn_patch.importlib, "import_module", import_module)

    assert not ensure_mindspeed_gdn_conv1d()


def test_has_mindspeed_gdn_conv1d_handles_missing_module_attribute():
    assert not has_mindspeed_gdn_conv1d(types.SimpleNamespace())


def test_has_mindspeed_gdn_model_classes_rejects_captured_mcore_class():
    mindspeed_class = type("GatedDeltaNet", (), {})
    mindspeed_class.__module__ = "mindspeed.core.ssm.gated_delta_net"
    mcore_class = type("GatedDeltaNet", (), {})
    mcore_class.__module__ = "megatron.core.ssm.gated_delta_net"

    assert has_mindspeed_gdn_model_classes(mindspeed_class, mindspeed_class)
    assert not has_mindspeed_gdn_model_classes(mindspeed_class, mcore_class)


def test_ensure_mindspeed_gdn_conv1d_keeps_binding_when_backend_lacks_conv1d(
    monkeypatch,
):
    """Test that a backend without causal_conv1d leaves existing bindings intact."""
    original = object()
    modules = {
        "megatron.core.ssm.gated_delta_net": types.SimpleNamespace(
            causal_conv1d=original
        ),
        "mindspeed.core.ssm.gated_delta_net": types.SimpleNamespace(
            causal_conv1d=original
        ),
        "mindspeed.core.ssm.gdn_backend": types.SimpleNamespace(
            load_gdn_operators=types.SimpleNamespace
        ),
    }
    monkeypatch.setattr(gdn_patch.importlib, "import_module", modules.__getitem__)

    assert not ensure_mindspeed_gdn_conv1d()
    assert modules["megatron.core.ssm.gated_delta_net"].causal_conv1d is original
    assert modules["mindspeed.core.ssm.gated_delta_net"].causal_conv1d is original
