# SPDX-License-Identifier: Apache-2.0
"""Multi-writer HF export using Megatron-Bridge's existing conversion APIs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def mtp_layer_prefixes(hf_config: Any) -> tuple[str, ...]:
    """GLM/DeepSeek append next-token predictors after the base HF layers."""
    text_config = getattr(hf_config, "text_config", hf_config)
    count = getattr(text_config, "num_nextn_predict_layers", 0) or 0
    layers = getattr(text_config, "num_hidden_layers", None)
    if not count or layers is None:
        return ()
    return tuple(f"model.layers.{i}." for i in range(layers, layers + count))


@contextmanager
def hf_save_grad_buffers(models: list, platform: Any) -> Iterator[None]:
    """Discard independent, finished-step gradients during weight-only export.

    Native restoration preserves main_grad/bucket views and zeros the storage,
    exactly as the next training step's zero_grad would. Skip shared storage or
    overlapped parameter-gather configurations: gradients can hold live weights.
    """
    candidates = [
        model
        for model in models
        if hasattr(model, "offload_grad_buffers")
        and hasattr(model, "restore_grad_buffers")
        and not model.ddp_config.overlap_param_gather
        and not getattr(model, "overlap_param_gather_with_optimizer_step", False)
        and not getattr(model.ddp_config, "reuse_grad_buf_for_mxfp8_param_ag", False)
    ]
    if not candidates:
        yield
        return
    param_storages = {
        param.untyped_storage().data_ptr()
        for model in models
        if hasattr(model, "parameters")
        for param in model.parameters()
    }
    # Colocation may retain grad_data_size after restoring the storage. Its
    # actual allocation, not this historical size, determines offload status.
    candidates = [
        model
        for model in candidates
        if any(
            buffer.grad_data is not None
            for buffer in model.buffers + model.expert_parallel_buffers
        )
        and all(
            buffer.grad_data is None
            or (
                buffer.grad_data.untyped_storage().nbytes() > 0
                and buffer.grad_data.untyped_storage().data_ptr() not in param_storages
            )
            for buffer in model.buffers + model.expert_parallel_buffers
        )
    ]
    if not candidates:
        yield
        return
    platform.synchronize()
    released = []
    try:
        for model in candidates:
            released.append(model)
            model.offload_grad_buffers(synchronize=False, empty_cache=False)
        platform.clear_memory()
        yield
    finally:
        # Free export temporaries before re-allocating the gradient buffers.
        try:
            platform.clear_memory()
        finally:
            for model in reversed(released):
                model.restore_grad_buffers(synchronize=False)
            platform.synchronize()


def writer_filenames(
    weight_map: Mapping[str, str],
    rank: int,
    world_size: int,
    stride: int,
) -> set[str]:
    """Match SafeTensorsStateSource's sorted, round-robin shard ownership."""
    if stride < 1:
        raise ValueError("HF save writer stride must be positive")
    if rank % stride:
        return set()
    n_writers = (world_size + stride - 1) // stride
    return set(sorted(set(weight_map.values()))[rank // stride :: n_writers])


def writer_cpu_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    weight_map: Mapping[str, str],
    filenames: set[str],
    verification: dict[str, Any] | None = None,
    executor: Executor | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """All ranks consume every collective; only each shard's writer copies to CPU.

    Native saving only uses a tensor's payload on its owning writer. Elsewhere
    yield an empty CPU placeholder so its loop variable cannot retain the last
    full device tensor while the next collective reconstructs another one.
    Non-writers must still consume every conversion task.
    """
    placeholder = torch.empty(0, device="cpu")
    for name, tensor in weights:
        if weight_map.get(name) in filenames:
            tensor = tensor.detach().cpu().contiguous()
            if verification is not None:
                verification[name] = (
                    executor.submit(_fingerprint, tensor)
                    if executor is not None
                    else _fingerprint(tensor)
                )
        else:
            tensor = placeholder
        yield name, tensor
        del tensor


def _fingerprint(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": hashlib.sha256(
            memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
        ).hexdigest(),
    }


@torch.no_grad()
def save_hf_distributed(
    bridge: Any,
    model: list,
    path: str,
    *,
    source_path: str | None,
    stride: int,
    mtp_head_dropped: bool,
    mtp_prefixes: tuple[str, ...] = ("mtp.",),
    verify: bool = False,
) -> None:
    """Preserve native HF conversion, artifacts, shard layout and index writing.

    This opt-in path requires a non-quantized, source-backed safetensors model.
    The caller retains responsibility for restoring an intentionally dropped MTP
    head, saving tokenizer/processor overrides, and synchronizing completion.
    """
    from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
    from modelopt.torch.quantization.utils import is_quantized

    pretrained = bridge.hf_pretrained
    source = getattr(getattr(pretrained, "state", None), "source", None)
    if not isinstance(source, SafeTensorsStateSource) or not source.key_to_filename_map:
        raise ValueError("Distributed HF export requires source safetensors shards")
    if bridge.export_weight_dtype == "fp8" or any(is_quantized(m) for m in model):
        raise ValueError("Distributed HF export supports only unquantized weights")

    ignored = mtp_prefixes if mtp_head_dropped else ()
    weight_map = {
        name: filename
        for name, filename in source.key_to_filename_map.items()
        if not name.startswith(ignored)
    }
    rank = dist.get_rank()
    filenames = writer_filenames(weight_map, rank, dist.get_world_size(), stride)
    if rank == 0:
        pretrained.save_artifacts(
            path,
            original_source_path=source_path,
            additional_files=getattr(
                bridge._model_bridge, "ADDITIONAL_FILE_PATTERNS", None
            )
            or None,
        )
    dist.barrier()

    verification = {} if verify else None
    # Hashes read immutable CPU copies, concurrently with conversion/I/O. Hashing
    # inline would make every rank wait for the owner's SHA256 at each yield.
    with (
        ThreadPoolExecutor(max_workers=1) if verify and filenames else nullcontext(None)
    ) as executor:
        weights = writer_cpu_weights(
            bridge.export_hf_weights(model, cpu=False),
            weight_map,
            filenames,
            verification,
            executor,
        )
        source.save_generator(
            weights,
            path,
            strict=not mtp_head_dropped,
            distributed_save=True,
            save_every_n_ranks=stride,
            ignored_source_key_prefixes=ignored,
        )
        if verification is not None and filenames:
            fingerprints = {
                name: future.result() for name, future in verification.items()
            }
            with open(Path(path) / f"areal-export-rank-{rank:05d}.json", "w") as f:
                json.dump(fingerprints, f, sort_keys=True)
    dist.barrier()
