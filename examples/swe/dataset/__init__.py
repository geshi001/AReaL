"""Unified dataset loading for SWE agent examples."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset

from examples.swe.dataset._common import NormalizedRecord
from examples.swe.dataset.multi_swe_bench import (
    build_multi_swe_bench_eval_script,
    build_multi_swe_bench_eval_setup_script,
)
from examples.swe.dataset.multi_swe_bench import matches as _is_multi_swe_bench_row
from examples.swe.dataset.multi_swe_bench import normalize as _normalize_multi_swe_bench
from examples.swe.dataset.r2e_gym import (
    PARQUET_COLUMNS as _R2E_GYM_PARQUET_COLUMNS,
)
from examples.swe.dataset.r2e_gym import build_r2e_gym_eval_script
from examples.swe.dataset.r2e_gym import matches as _is_r2e_gym_row
from examples.swe.dataset.r2e_gym import normalize as _normalize_r2e_gym
from examples.swe.dataset.scale_swe import (
    build_scaleswe_eval_script,
    build_scaleswe_eval_setup_script,
)
from examples.swe.dataset.scale_swe import matches as _is_scale_swe_row
from examples.swe.dataset.scale_swe import normalize as _normalize_scale_swe
from examples.swe.dataset.swe_bench import (
    build_swebench_test_cmd_eval_script,
    build_swebench_test_cmd_eval_setup_script,
)
from examples.swe.dataset.swe_bench import matches as _is_swe_bench_row
from examples.swe.dataset.swe_bench import normalize as _normalize_swe_bench
from examples.swe.dataset.swe_bench_raw import matches as _is_raw_swe_bench_row
from examples.swe.dataset.swe_bench_raw import normalize as _normalize_raw_swe_bench
from examples.swe.dataset.swe_rebench_v2 import (
    build_swe_rebench_v2_eval_script,
    build_swe_rebench_v2_eval_setup_script,
)
from examples.swe.dataset.swe_rebench_v2 import matches as _is_swe_rebench_v2_row
from examples.swe.dataset.swe_rebench_v2 import normalize as _normalize_swe_rebench_v2

from areal.utils import logging

logger = logging.getLogger("SWEDataset")

__all__ = [
    "build_r2e_gym_eval_script",
    "build_multi_swe_bench_eval_script",
    "build_multi_swe_bench_eval_setup_script",
    "build_scaleswe_eval_script",
    "build_scaleswe_eval_setup_script",
    "build_swe_rebench_v2_eval_script",
    "build_swe_rebench_v2_eval_setup_script",
    "build_swebench_test_cmd_eval_script",
    "build_swebench_test_cmd_eval_setup_script",
    "get_swe_dataset",
    "get_swe_dataset_from_config",
    "resolve_swe_dataset_path",
]


@dataclass(frozen=True)
class _DatasetAdapter:
    dataset_id: str
    matches: Callable[[dict[str, Any]], bool]
    normalize: Callable[[dict[str, Any]], NormalizedRecord]


_DATASET_ADAPTERS = (
    _DatasetAdapter("r2e_gym", _is_r2e_gym_row, _normalize_r2e_gym),
    _DatasetAdapter("scale_swe", _is_scale_swe_row, _normalize_scale_swe),
    _DatasetAdapter(
        "swe_rebench_v2", _is_swe_rebench_v2_row, _normalize_swe_rebench_v2
    ),
    _DatasetAdapter(
        "multi_swe_bench", _is_multi_swe_bench_row, _normalize_multi_swe_bench
    ),
    _DatasetAdapter("swe_bench", _is_raw_swe_bench_row, _normalize_raw_swe_bench),
    _DatasetAdapter("swe_bench", _is_swe_bench_row, _normalize_swe_bench),
)


def _load_swe_rows(path: Path) -> Iterable[dict[str, Any]]:
    """Yield SWE rows without retaining the source dataset twice in memory."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        schema = parquet_file.schema_arrow
        extra_index = schema.get_field_index("extra_info")
        if extra_index >= 0:
            extra_type = schema.field(extra_index).type
            instance_index = extra_type.get_field_index("instance")
        else:
            instance_index = -1
        if instance_index >= 0:
            instance_type = extra_type.field(instance_index).type
            is_r2e_gym = (
                instance_type.get_field_index("expected_output_json") >= 0
                and instance_type.get_field_index("docker_image") >= 0
            )
        else:
            is_r2e_gym = False

        if is_r2e_gym:
            for batch in parquet_file.iter_batches(
                batch_size=64,
                columns=list(_R2E_GYM_PARQUET_COLUMNS),
            ):
                yield from batch.to_pylist()
            return

        dataset = Dataset.from_parquet(str(path))
        for item in dataset:
            yield dict(item)
        return

    with path.open(encoding="utf-8") as dataset_file:
        for line in dataset_file:
            line = line.strip()
            if line:
                yield json.loads(line)


def _normalize_swe_row(item: dict[str, Any]) -> NormalizedRecord:
    for adapter in _DATASET_ADAPTERS:
        if adapter.matches(item):
            return adapter.normalize(item)
    raise ValueError(
        "Unsupported SWE dataset row; expected R2E-Gym, Scale-SWE, "
        "SWE-rebench-V2, Multi-SWE-bench, or SWE-bench schema, "
        f"got fields={sorted(item)[:15]}"
    )


def get_swe_dataset(
    dataset_path: str,
    split: str = "train",
    min_items: int = 64,
) -> Dataset:
    """Normalize supported SWE datasets into one task protocol.

    The returned dataset always carries the fields consumed by
    :class:`examples.swe.agent.SWEAgentWorkflow`: task identity and prompt,
    sandbox image/workdir, sandbox preparation commands, patch exclusions, and
    a self-contained binary evaluator. Dataset-specific source payloads are not
    retained after their evaluator has been constructed; this is particularly
    important for R2E-Gym, whose raw rows contain very large execution logs.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"SWE dataset not found: {dataset_path}")

    dataset_items: list[dict[str, Any]] = []
    dataset_counts: Counter[str] = Counter()
    generated_eval_scripts = 0
    normalized_nested_instances = 0
    rewritten_images = 0
    for row_number, item in enumerate(_load_swe_rows(path), start=1):
        try:
            normalized = _normalize_swe_row(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: row {row_number}: {exc}") from exc
        dataset_items.append(normalized.record)
        dataset_counts[normalized.record["dataset_id"]] += 1
        generated_eval_scripts += int(normalized.generated_eval_script)
        normalized_nested_instances += int(normalized.nested_instance)
        rewritten_images += int(normalized.rewritten_image)

    if not dataset_items:
        raise ValueError(f"No valid items found in dataset: {dataset_path}")

    if len(dataset_items) < min_items:
        original_items = dataset_items.copy()
        while len(dataset_items) < min_items:
            dataset_items.extend(original_items)

    dataset = Dataset.from_list(dataset_items)
    logger.info(
        f"Created SWE dataset with {len(dataset)} items from {dataset_path} "
        f"(split={split}, dataset_counts={dict(dataset_counts)}, "
        f"generated_eval_scripts={generated_eval_scripts}, "
        f"normalized_nested_instances={normalized_nested_instances}, "
        f"rewritten_images={rewritten_images})"
    )
    return dataset


def resolve_swe_dataset_path(dataset_path: str, dataset_root: str = "") -> str:
    """Resolve a configured dataset path identically in train and rollout-only."""
    path = Path(dataset_path)
    if path.is_absolute() or path.exists() or not dataset_root:
        return str(path)
    candidate = Path(dataset_root) / path
    return str(candidate if candidate.exists() else path)


def get_swe_dataset_from_config(
    dataset_config: Any,
    *,
    dataset_root: str = "",
    split: str,
    min_items: int,
) -> Dataset:
    """Load a dataset config through the shared path and schema adapters."""
    path = resolve_swe_dataset_path(dataset_config.path, dataset_root)
    return get_swe_dataset(path, split=split, min_items=min_items)
