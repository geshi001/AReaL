"""Tests for exact training-batch trajectory provenance."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from areal.infra.workflow_executor import WorkflowExecutor
from areal.utils.training_manifest import (
    ROLLOUT_PROVENANCE_KEY,
    build_rollout_provenance,
    decode_rollout_provenance,
    encode_rollout_provenance,
    get_trajectory_dump_version,
    pop_training_manifest_records,
    write_training_manifest,
)


class _FakeTokenizer:
    def decode(self, ids: list[int], **_kwargs) -> str:
        return f"[{len(ids)} tokens]"


def _trajectory_with_provenance() -> dict:
    trajectory = {
        "input_ids": torch.arange(12).reshape(3, 4),
        "attention_mask": torch.ones((3, 4), dtype=torch.bool),
        "loss_mask": torch.tensor(
            [[0, 1, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]],
            dtype=torch.int32,
        ),
        "versions": torch.tensor(
            [[-1, 3, 3, 3], [-1, 2, 3, 3], [-1, 3, 3, -1]],
            dtype=torch.int32,
        ),
        "rewards": torch.tensor([1.0, 1.0, 0.0]),
        "begin_of_trajectory": torch.tensor([1, 0, 1], dtype=torch.int32),
    }
    provenance = build_rollout_provenance(
        task_id=17,
        data={
            "data_id": "row-4",
            "dataset_id": "r2e-gym",
            "data_source": "R2E-Gym/4517-train",
            "instance_id": "repo__issue-4",
        },
        dump_version=get_trajectory_dump_version(trajectory, default_version=9),
        should_accept_fn=lambda _: True,
        accepted=True,
    )
    trajectory[ROLLOUT_PROVENANCE_KEY] = encode_rollout_provenance(provenance)
    return trajectory


def test_pop_training_manifest_records_links_exact_jsonl_rows():
    """Manifest entries preserve task, trajectory, row, and token versions."""
    trajectory = _trajectory_with_provenance()

    records = pop_training_manifest_records([trajectory])

    assert ROLLOUT_PROVENANCE_KEY not in trajectory
    assert len(records) == 2
    first, second = records
    assert first["task_id"] == 17
    assert first["data_id"] == "row-4"
    assert first["dataset_id"] == "r2e-gym"
    assert first["data_source"] == "R2E-Gym/4517-train"
    assert first["instance_id"] == "repo__issue-4"
    assert first["trajectory_idx"] == 0
    assert first["dump_version"] == 3
    assert first["dump_file"] == "rollout/3/17.jsonl"
    assert first["dynamic_filter"]["applied"] is True
    assert [row["jsonl_line"] for row in first["rows"]] == [1, 2]
    assert first["rows"][1]["head_version"] == 2
    assert first["rows"][1]["tail_version"] == 3
    assert first["rows"][1]["version_rle"] == [[2, 1], [3, 1]]
    assert second["trajectory_idx"] == 1
    assert second["reward"] == 0.0
    assert second["rows"][0]["dumped"] is False
    assert second["rows"][0]["jsonl_line"] is None


def test_pop_training_manifest_records_uses_precomputed_remote_metadata():
    """Controller-side extraction does not fetch or inspect remote tensors."""
    expected = {"task_id": 8, "trajectory_idx": 2, "rows": []}
    rollout_batch = [
        {
            "attention_mask": object(),
            ROLLOUT_PROVENANCE_KEY: {"training_records": [expected]},
        }
    ]

    records = pop_training_manifest_records(rollout_batch)

    assert records == [expected]
    assert records[0] is not expected
    assert ROLLOUT_PROVENANCE_KEY not in rollout_batch[0]


def test_write_training_manifest_creates_version_transition_file(tmp_path):
    """One atomic JSONL file describes one committed weight transition."""
    records = pop_training_manifest_records([_trajectory_with_provenance()])

    output_path = write_training_manifest(
        manifest_dir=str(tmp_path),
        global_step=3,
        from_version=3,
        to_version=4,
        records=records,
        dynamic_bs=True,
    )

    assert output_path == str(tmp_path / "3.jsonl")
    lines = [
        json.loads(line) for line in (tmp_path / "3.jsonl").read_text().splitlines()
    ]
    header = lines[0]
    assert header == {
        "record_type": "batch",
        "schema_version": 1,
        "global_step": 3,
        "from_version": 3,
        "to_version": 4,
        "dynamic_filtering": {
            "enabled": True,
            "dynamic_batch_size": True,
        },
        "n_tasks": 1,
        "n_trajectories": 2,
        "n_rows": 3,
        "task_ids": [17],
    }
    assert all(record["from_version"] == 3 for record in lines[1:])
    assert all(record["to_version"] == 4 for record in lines[1:])
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.asyncio
async def test_dynamic_filter_rejection_is_tagged_before_dump():
    """Rejected filtered trajectories are observable but never returned to train."""
    trajectory = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1]], dtype=torch.int32),
        "versions": torch.tensor([[-1, 5]], dtype=torch.int32),
        "rewards": torch.tensor([1.0]),
    }
    workflow = SimpleNamespace(arun_episode=AsyncMock(return_value=trajectory))
    executor = object.__new__(WorkflowExecutor)
    executor.inference_engine = MagicMock()
    executor.inference_engine.get_version.return_value = 5
    executor._staleness_manager = MagicMock()
    executor.logger = MagicMock()
    executor._dump_trajectory = AsyncMock(return_value=(True, ""))
    executor.config = SimpleNamespace(
        check_trajectory_format=False,
        dump_to_file=True,
        enable_rollout_tracing=False,
    )
    pending_task = SimpleNamespace(
        task_id=23,
        data={"data_id": "row-9", "instance_id": "repo__issue-9"},
        workflow=workflow,
        should_accept_fn=lambda _: False,
        is_eval=False,
    )

    result = await executor._create_workflow_task(pending_task)()

    assert result is None
    dumped = executor._dump_trajectory.await_args.args[0]
    provenance = decode_rollout_provenance(dumped[ROLLOUT_PROVENANCE_KEY])
    assert provenance["task_id"] == 23
    assert provenance["dump_version"] == 5
    assert provenance["dynamic_filter"]["applied"] is True
    assert provenance["dynamic_filter"]["accepted"] is False
    assert provenance["training_records"][0]["dynamic_filter"]["accepted"] is False


@pytest.mark.asyncio
async def test_rollout_dump_exposes_dataset_and_filter_identity(tmp_path):
    """Rollout JSONL records provide the identity referenced by manifests."""
    trajectory = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1]], dtype=torch.int32),
        "versions": torch.tensor([[-1, 4]], dtype=torch.int32),
        "rewards": torch.tensor([1.0]),
    }
    provenance = build_rollout_provenance(
        task_id=31,
        data={
            "dataset_id": "swe-bench-verified",
            "data_source": "SWE-bench_Verified",
            "instance_id": "django__django-10097",
        },
        dump_version=4,
        should_accept_fn=lambda _: False,
        accepted=False,
    )
    provenance["training_records"] = []
    trajectory[ROLLOUT_PROVENANCE_KEY] = encode_rollout_provenance(provenance)
    executor = object.__new__(WorkflowExecutor)
    executor.logger = MagicMock()
    executor._get_dump_dir = lambda _is_eval: str(tmp_path)
    executor._get_tokenizer = lambda: _FakeTokenizer()

    success, reason = await executor._dump_trajectory(
        trajectory, task_id=31, is_eval=False
    )

    assert success, reason
    record = json.loads((tmp_path / "4" / "31.jsonl").read_text().strip())
    assert record["dataset_id"] == "swe-bench-verified"
    assert record["data_source"] == "SWE-bench_Verified"
    assert record["instance_id"] == "django__django-10097"
    assert record["dynamic_filter"]["applied"] is True
    assert record["dynamic_filter"]["accepted"] is False
