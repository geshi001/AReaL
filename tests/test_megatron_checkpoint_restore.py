# SPDX-License-Identifier: Apache-2.0
"""Model-only restore must initialize optimizer master weights from the model."""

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
