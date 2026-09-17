# SPDX-License-Identifier: Apache-2.0

"""Training-batch provenance for asynchronously generated trajectories."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import torch

ROLLOUT_PROVENANCE_KEY = "_rollout_provenance"
TRAINING_MANIFEST_SCHEMA_VERSION = 1


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def build_rollout_provenance(
    *,
    task_id: int,
    data: dict[str, Any],
    dump_version: int,
    should_accept_fn: Callable[[dict[str, Any]], bool] | None,
    accepted: bool,
) -> dict[str, Any]:
    """Build JSON-serializable provenance before a rollout leaves its worker."""
    filter_name = None
    if should_accept_fn is not None:
        module = getattr(should_accept_fn, "__module__", "")
        qualname = getattr(
            should_accept_fn,
            "__qualname__",
            getattr(should_accept_fn, "__name__", type(should_accept_fn).__name__),
        )
        filter_name = f"{module}.{qualname}" if module else qualname

    return {
        "task_id": int(task_id),
        "data_id": _optional_string(data.get("data_id")),
        "dataset_id": _optional_string(data.get("dataset_id")),
        "data_source": _optional_string(data.get("data_source")),
        "instance_id": _optional_string(data.get("instance_id")),
        "dump_version": int(dump_version),
        "dynamic_filter": {
            "applied": should_accept_fn is not None,
            "accepted": bool(accepted),
            "name": filter_name,
        },
    }


def encode_rollout_provenance(provenance: dict[str, Any]) -> str:
    """Keep variable-length provenance opaque to tensor-container collectives."""
    return json.dumps(provenance, separators=(",", ":"), sort_keys=True)


def decode_rollout_provenance(value: Any) -> dict[str, Any]:
    """Decode provenance after RPC and distributed tensor transport."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError(
            f"{ROLLOUT_PROVENANCE_KEY} must be JSON or a dict, got {type(value)}"
        )
    return value


def get_trajectory_dump_version(
    trajectory: dict[str, Any], default_version: int
) -> int:
    """Return the version directory used by the trajectory JSONL dumper."""
    versions = trajectory.get("versions")
    if torch.is_tensor(versions) and versions.numel() > 0:
        return int(versions.max().item())
    return int(default_version)


def _compute_output_versions(
    sample_versions: list[int], mask: list[int]
) -> tuple[int, int, list[list[int]]]:
    output_versions = [int(v) for v, m in zip(sample_versions, mask) if m == 1]
    head = min(output_versions) if output_versions else -1
    tail = max(output_versions) if output_versions else -1
    version_rle: list[list[int]] = []
    for version in output_versions:
        if version_rle and version_rle[-1][0] == version:
            version_rle[-1][1] += 1
        else:
            version_rle.append([version, 1])
    return head, tail, version_rle


def _compute_trajectory_indices(begin_flags: list[int]) -> tuple[list[int], list[int]]:
    trajectory_indices: list[int] = []
    row_indices: list[int] = []
    trajectory_idx = -1
    row_idx = -1
    for flag in begin_flags:
        if flag not in (0, 1):
            raise ValueError(f"begin_of_trajectory must contain 0 or 1, got {flag}")
        if flag == 1:
            trajectory_idx += 1
            row_idx = 0
        elif trajectory_idx < 0:
            raise ValueError("the first row must begin a trajectory")
        else:
            row_idx += 1
        trajectory_indices.append(trajectory_idx)
        row_indices.append(row_idx)
    return trajectory_indices, row_indices


def build_task_training_manifest_records(
    task_trajectory: dict[str, Any], provenance: dict[str, Any]
) -> list[dict[str, Any]]:
    """Describe one completed task while its trajectory tensors are local."""
    attention_mask = task_trajectory["attention_mask"]
    loss_mask = task_trajectory["loss_mask"]
    rewards = task_trajectory["rewards"]
    versions = task_trajectory.get("versions")
    batch_size = int(attention_mask.shape[0])

    trajectory_starts = task_trajectory.get("begin_of_trajectory")
    if trajectory_starts is None:
        begin_flags = [1] * batch_size
    else:
        begin_flags = [
            int(bool(value))
            for value in trajectory_starts.detach().cpu().reshape(-1).tolist()
        ]
    if len(begin_flags) != batch_size:
        raise ValueError(
            f"begin_of_trajectory has {len(begin_flags)} rows, expected {batch_size}"
        )
    trajectory_indices, row_indices = _compute_trajectory_indices(begin_flags)

    task_id = int(provenance["task_id"])
    dump_version = int(provenance["dump_version"])
    dump_file = f"rollout/{dump_version}/{task_id}.jsonl"
    task_records: dict[int, dict[str, Any]] = {}
    next_dump_line = 1

    for sample_idx in range(batch_size):
        seqlen = int(attention_mask[sample_idx].sum().item())
        mask = loss_mask[sample_idx, :seqlen].detach().cpu().to(torch.int32).tolist()
        dumped = seqlen > 0 and bool(mask) and mask[-1] == 1
        dump_line = next_dump_line if dumped else None
        if dumped:
            next_dump_line += 1

        if versions is None:
            sample_versions = [dump_version] * seqlen
        else:
            sample_versions = (
                versions[sample_idx, :seqlen].detach().cpu().to(torch.int32).tolist()
            )
        head_version, tail_version, version_rle = _compute_output_versions(
            sample_versions, mask
        )
        trajectory_idx = trajectory_indices[sample_idx]
        record = task_records.setdefault(
            trajectory_idx,
            {
                "record_type": "trajectory",
                "task_id": task_id,
                "data_id": provenance.get("data_id"),
                "dataset_id": provenance.get("dataset_id"),
                "data_source": provenance.get("data_source"),
                "instance_id": provenance.get("instance_id"),
                "trajectory_idx": trajectory_idx,
                "reward": float(rewards[sample_idx].item()),
                "dump_version": dump_version,
                "dump_file": dump_file,
                "dynamic_filter": dict(provenance["dynamic_filter"]),
                "rows": [],
            },
        )
        record["rows"].append(
            {
                "sample_idx": sample_idx,
                "row_idx_in_trajectory": row_indices[sample_idx],
                "reward": float(rewards[sample_idx].item()),
                "jsonl_line": dump_line,
                "dumped": dumped,
                "head_version": head_version,
                "tail_version": tail_version,
                "version_rle": version_rle,
            }
        )

    return list(task_records.values())


def pop_training_manifest_records(
    rollout_batch: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove rollout-only metadata and return precomputed consumed records."""
    records: list[dict[str, Any]] = []
    for task_trajectory in rollout_batch:
        provenance = task_trajectory.pop(ROLLOUT_PROVENANCE_KEY, None)
        if provenance is None:
            continue
        provenance = decode_rollout_provenance(provenance)
        task_records = provenance.get("training_records")
        if task_records is None:
            task_records = build_task_training_manifest_records(
                task_trajectory, provenance
            )
        records.extend(deepcopy(task_records))
    return records


def write_training_manifest(
    *,
    manifest_dir: str,
    global_step: int,
    from_version: int,
    to_version: int,
    records: list[dict[str, Any]],
    dynamic_bs: bool,
) -> str:
    """Atomically write one JSONL manifest for a committed weight transition."""
    os.makedirs(manifest_dir, exist_ok=True)
    records = sorted(records, key=lambda x: (x["task_id"], x["trajectory_idx"]))
    task_ids = sorted({int(record["task_id"]) for record in records})
    header = {
        "record_type": "batch",
        "schema_version": TRAINING_MANIFEST_SCHEMA_VERSION,
        "global_step": int(global_step),
        "from_version": int(from_version),
        "to_version": int(to_version),
        "dynamic_filtering": {
            "enabled": any(
                bool(record["dynamic_filter"]["applied"]) for record in records
            ),
            "dynamic_batch_size": bool(dynamic_bs),
        },
        "n_tasks": len(task_ids),
        "n_trajectories": len(records),
        "n_rows": sum(len(record["rows"]) for record in records),
        "task_ids": task_ids,
    }
    for record in records:
        record["global_step"] = int(global_step)
        record["from_version"] = int(from_version)
        record["to_version"] = int(to_version)

    output_path = os.path.join(manifest_dir, f"{from_version}.jsonl")
    fd, temporary_path = tempfile.mkstemp(
        dir=manifest_dir, prefix=f".{from_version}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(header, sort_keys=True) + "\n")
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    except BaseException:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise
    return output_path
