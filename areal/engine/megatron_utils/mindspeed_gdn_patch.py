# SPDX-License-Identifier: Apache-2.0
"""Runtime fix-ups for MindSpeed's packed-capable GatedDeltaNet."""

import importlib
from typing import Any

import torch

from areal.utils import logging

logger = logging.getLogger("MegatronEngine")


def wrap_gdn_mixed_precision(config: Any, model: torch.nn.Module) -> torch.nn.Module:
    """Keep GDN's FP32 decay/norm parameters before DDP allocates its buffers.

    Float16Module otherwise casts these HF FP32 weights to BF16, losing source
    precision even at zero learning rate. Preserve their initial values too.
    """
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.transformer.module import Float16Module

    preserved = [
        (param, param.detach().float())
        for module in model.modules()
        if isinstance(module, GatedDeltaNet)
        for param in (module.A_log, module.out_norm.weight)
    ]
    wrapped = Float16Module(config, model)
    for param, data in preserved:
        param.data = data
    return wrapped


def has_mindspeed_gdn_model_classes(*gdn_classes: type) -> bool:
    """Return whether all captured GDN classes come from MindSpeed."""
    return all(cls.__module__.startswith("mindspeed") for cls in gdn_classes)


def has_mindspeed_gdn_conv1d(mindspeed_gdn: object) -> bool:
    """Return whether MindSpeed's GDN module has a causal conv implementation."""
    return getattr(mindspeed_gdn, "causal_conv1d", None) is not None


def ensure_mindspeed_gdn_conv1d() -> bool:
    """Bind the selected MindSpeed backend's causal conv into MCore GDN.

    Returns True when a varlen conv implementation is available afterwards.
    """
    try:
        mcore_gdn = importlib.import_module("megatron.core.ssm.gated_delta_net")
        ms_gdn = importlib.import_module("mindspeed.core.ssm.gated_delta_net")
    except ImportError:
        return False

    try:
        backend = importlib.import_module("mindspeed.core.ssm.gdn_backend")
        npu_conv = backend.load_gdn_operators().causal_conv1d
    except (AttributeError, ImportError):
        return False

    if (
        getattr(mcore_gdn, "causal_conv1d", None) is npu_conv
        and getattr(ms_gdn, "causal_conv1d", None) is npu_conv
    ):
        return True

    mcore_gdn.causal_conv1d = npu_conv
    ms_gdn.causal_conv1d = npu_conv
    logger.info("Activated the selected MindSpeed GDN causal_conv1d backend.")
    return True
