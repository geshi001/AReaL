# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.test_megatron_bridge_config import _load_function

from areal.engine.awex_writer import AwexMegatronWriterAdapter


def test_frozen_mtp_provider_distributes_current_actor_state(monkeypatch):
    state = SimpleNamespace(
        shards={
            "mtp": {
                f"mtp.layer{i}.weight": torch.full((i + 1, 3), float(i))
                for i in range(9)
            }
        }
    )
    engine = SimpleNamespace(
        mcore_config=SimpleNamespace(enable_mtp_training=False),
        cpu_group=object(),
        _frozen_mtp_state=state,
        _run_hf_rank_zero=lambda operation: operation(),
    )
    adapter = AwexMegatronWriterAdapter.__new__(AwexMegatronWriterAdapter)
    adapter._engine = engine
    adapter.hf_config = SimpleNamespace(
        text_config=SimpleNamespace(num_key_value_heads=2)
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    captured = []

    def scatter(output, partitions, *, group, group_src):
        assert group is engine.cpu_group and group_src == 0
        captured.append(partitions)
        output[0] = partitions[0]

    monkeypatch.setattr(dist, "scatter_object_list", scatter)
    conf = {"has_mtp": True, "infer_atten_tp_size": 4}
    first = adapter.get_frozen_hf_parameters(conf)
    flat = {key: tensor for part in captured[0] for key, tensor in part.items()}
    assert set(flat) == set(state.shards["mtp"])
    assert all(captured[0])
    assert first is captured[0][0]
    for key, tensor in flat.items():
        assert tensor.device.type == "cpu"
        torch.testing.assert_close(tensor, state.shards["mtp"][key], rtol=0, atol=0)
    engine._frozen_mtp_state = SimpleNamespace(
        shards={"new": {"mtp.fc.weight": torch.full((2, 4), 11.0)}}
    )
    adapter.get_frozen_hf_parameters(conf)
    assert list(key for part in captured[1] for key in part) == ["mtp.fc.weight"]
    captured.clear()
    assert adapter.get_frozen_hf_parameters({"has_mtp": False}) == {}
    assert not captured


def test_trained_mtp_provider_does_not_request_frozen_state():
    adapter = AwexMegatronWriterAdapter.__new__(AwexMegatronWriterAdapter)
    adapter._engine = SimpleNamespace(
        mcore_config=SimpleNamespace(enable_mtp_training=True)
    )
    assert adapter.get_frozen_hf_parameters({"has_mtp": True}) == {}


def test_trained_mtp_connects_awex_writer():
    writer = SimpleNamespace(initialize=lambda: None)
    connect = _load_function(
        "areal/engine/megatron_engine.py",
        "connect_engine",
        {
            "DistRolloutCoordinator": lambda **kwargs: object(),
            "AwexMegatronWriterAdapter": lambda *args: writer,
            "current_platform": SimpleNamespace(synchronize=lambda: None),
            "dist": SimpleNamespace(barrier=lambda **kwargs: None),
        },
    )
    engine = SimpleNamespace(
        rollout_engine=None,
        mcore_config=SimpleNamespace(enable_mtp_training=True),
        _awex_writers={},
        cpu_group=object(),
    )
    meta = SimpleNamespace(type="awex", meta_server_addr="127.0.0.1:12345")
    rollout = object()
    connect(engine, rollout, meta)
    assert engine.rollout_engine is rollout
    assert engine.awex_writer is writer
    assert engine._awex_writers[meta.meta_server_addr] is writer
