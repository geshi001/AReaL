# SPDX-License-Identifier: Apache-2.0
"""Model-only restore must initialize optimizer master weights from the model."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("with_optimizer", [False, True])
def test_model_restore_refreshes_master_weights_only_without_optimizer(
    tmp_path, monkeypatch, with_optimizer
):
    pytest.importorskip("megatron.core")
    from areal.engine.megatron_utils import checkpointer

    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    master = model.weight.detach().float().clone()
    optimizer = Mock()
    optimizer.reload_model_params.side_effect = lambda: master.copy_(model.weight)
    optimizer.load_state_dict.side_effect = lambda _: master.fill_(3)
    manager = object.__new__(checkpointer.MegatronCheckpointManager)
    manager.model = [model]
    manager.optimizer = optimizer
    manager.rank = 0
    manager.use_dist_checkpointing = True
    manager.use_checkpoint_opt_param_scheduler = False
    manager.wait_async_saves = Mock()
    manager.generate_state_dict = Mock(return_value={})
    monkeypatch.setattr(
        checkpointer,
        "load_dist_checkpointing",
        lambda **_: {
            "model": {"weight": torch.ones_like(model.weight)},
            "optimizer": {},
        },
    )
    monkeypatch.setattr(
        checkpointer.mpu, "set_virtual_pipeline_model_parallel_rank", Mock()
    )

    manager.load_checkpoint(
        str(tmp_path), with_optimizer=with_optimizer, with_rng=False
    )

    torch.testing.assert_close(
        model.weight, torch.ones_like(model.weight), rtol=0, atol=0
    )
    expected = 3.0 if with_optimizer else 1.0
    torch.testing.assert_close(
        master, torch.full_like(master, expected), rtol=0, atol=0
    )
    assert optimizer.reload_model_params.call_count == int(not with_optimizer)
    assert optimizer.load_state_dict.call_count == int(with_optimizer)


@pytest.mark.parametrize(
    "tags", [("weights",), ("optimizer",), ("weights", "optimizer")]
)
@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_context_restores_released_storage_and_original_tags(tags, fail):
    """Non-TMS offload must be reversed even when is_offload is false."""
    pytest.importorskip("megatron.core")
    from areal.engine.megatron_engine import MegatronEngine

    engine = object.__new__(MegatronEngine)
    engine.is_offload = False
    engine.released_tags = set(tags)
    tensor = torch.arange(8.0)
    backup = tensor.clone()
    if "weights" in tags:
        tensor.untyped_storage().resize_(0)
        with pytest.raises(RuntimeError, match="storage"):
            tensor.narrow(0, 0, 4)

    def resume(selected):
        if "weights" in selected:
            tensor.untyped_storage().resize_(backup.nbytes)
            tensor.copy_(backup)
        engine.released_tags.difference_update(selected)

    def release(selected):
        if "weights" in selected:
            backup.copy_(tensor)
            tensor.untyped_storage().resize_(0)
        engine.released_tags.update(selected)

    engine.resume_memory_occupation = Mock(side_effect=resume)
    engine.release_memory_occupation = Mock(side_effect=release)

    with pytest.raises(ValueError, match="load failed") if fail else nullcontext():
        with engine._offload_aware_context():
            with engine._offload_aware_context():
                assert not engine.released_tags
                tensor.narrow(0, 0, 4).fill_(9)
                if fail:
                    raise ValueError("load failed")

    assert engine.released_tags == set(tags)
    engine.resume_memory_occupation.assert_called_once()
    engine.release_memory_occupation.assert_called_once()
    assert set(engine.resume_memory_occupation.call_args.args[0]) == set(tags)
    assert set(engine.release_memory_occupation.call_args.args[0]) == set(tags)
    actual = backup if "weights" in tags else tensor
    torch.testing.assert_close(actual[:4], torch.full((4,), 9.0), rtol=0, atol=0)
    if "weights" in tags:
        assert tensor.untyped_storage().nbytes() == 0


@pytest.mark.parametrize("tms_offloaded", [False, True])
def test_stats_export_only_onloads_tms_allocations(monkeypatch, tms_offloaded):
    """Non-TMS stats survive weight offload and must not restore model buffers."""
    pytest.importorskip("megatron.core")
    from areal.engine import megatron_engine

    engine = SimpleNamespace(
        parallel_strategy=SimpleNamespace(context_parallel_size=1),
        data_parallel_group=None,
        data_parallel_group_gloo=None,
        is_offload=tms_offloaded,
        released_tags=set() if tms_offloaded else {"weights", "optimizer"},
        _offload_aware_context=Mock(return_value=nullcontext()),
    )
    monkeypatch.setattr(
        megatron_engine.mpu, "get_pipeline_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        megatron_engine.stats_tracker, "export_all", lambda **_: {"grad_norm": 0.1}
    )

    assert megatron_engine.MegatronEngine.export_stats(engine) == {"grad_norm": 0.1}
    assert engine._offload_aware_context.call_count == int(tms_offloaded)
    assert engine.released_tags == (
        set() if tms_offloaded else {"weights", "optimizer"}
    )
