# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from areal.api.cli_args import MicroBatchSpec
from areal.engine.megatron_engine import MegatronEngine
from areal.engine.r3.asserts import R3Error
from areal.engine.r3.config import R3MoEConfig
from areal.utils.data import MicroBatchList

pytestmark = pytest.mark.npu


@pytest.mark.parametrize(
    "pp_rank,start,count", [(0, 0, 8), (1, 8, 11), (2, 19, 11), (3, 30, 10)]
)
def test_resolve_r3_local_moe_indices_uses_runtime_pipeline_config(
    monkeypatch, pp_rank, start, count
):
    """The provider config can still have PP=1 after the model is built with PP=4."""
    from megatron.core import parallel_state as mpu
    from megatron.core.transformer.pipeline_parallel_layer_layout import (
        PipelineParallelLayerLayout,
    )

    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: pp_rank)
    monkeypatch.setattr(
        mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None
    )
    layout = PipelineParallelLayerLayout("Et*8|t*11|t*11|t*10L", 4)
    engine = object.__new__(MegatronEngine)
    engine.tf_config = SimpleNamespace(
        pipeline_model_parallel_size=1, pipeline_model_parallel_layout=layout
    )
    engine.model = [
        SimpleNamespace(
            vp_stage=0,
            config=SimpleNamespace(
                pipeline_model_parallel_size=4, pipeline_model_parallel_layout=layout
            ),
        )
    ]
    engine._r3_moe_config = R3MoEConfig(
        num_layers=40,
        num_moe_layers=40,
        topk=8,
        moe_layer_indices=tuple(range(40)),
        global_to_moe_index={i: i for i in range(40)},
    )
    refs = [
        SimpleNamespace(layer_number=i, layer_number_is_global=True)
        for i in range(start, start + count)
    ]
    assert engine._resolve_r3_local_moe_indices(0, refs) == list(
        range(start, start + count)
    )


def _fake_engine(
    routed_experts: torch.Tensor,
    *,
    routing_valid: torch.Tensor | None = None,
    num_moe_layers: int = 2,
    topk: int = 2,
    num_moe_experts: int = 4,
) -> MegatronEngine:
    engine = object.__new__(MegatronEngine)
    engine._r3_enabled = True
    engine.enable_tree_training = False
    engine.is_vision_model = False
    engine.use_padded_seq = False
    engine.device = torch.device("cpu")
    engine._r3_pending_routed_experts = routed_experts
    engine._r3_pending_valid = (
        torch.ones(
            routed_experts.shape[0],
            dtype=torch.bool,
        )
        if routing_valid is None
        else routing_valid
    )
    engine._r3_moe_config = R3MoEConfig(
        num_layers=num_moe_layers,
        num_moe_layers=num_moe_layers,
        topk=topk,
        moe_layer_indices=tuple(range(num_moe_layers)),
        global_to_moe_index={idx: idx for idx in range(num_moe_layers)},
    )
    engine._r3_num_moe_experts = num_moe_experts
    return engine


def _fake_mb_list(batch_size: int) -> MicroBatchList:
    mbs = [{"cu_seqlens": torch.tensor([0, batch_size], dtype=torch.int32)}]
    return MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(n_mbs=1),
        forward_indices=None,
        mbs=mbs,
        padded_mbs=mbs,
        old_cu_seqlens_list=None,
        group_lens=[batch_size],
        padding_lengths=[0],
        padded_to_lengths=[batch_size],
    )


def test_prepare_r3_forward_context_rejects_layer_topk_mismatch():
    routed = torch.ones(1, 4, 3, 2, dtype=torch.int32)
    engine = _fake_engine(routed, num_moe_layers=2, topk=2)

    with pytest.raises(R3Error, match="layer/topk dims do not match"):
        engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))


@pytest.mark.parametrize("bad_expert_id", [-1, 4])
def test_begin_r3_replay_rejects_local_expert_id_out_of_range(
    bad_expert_id: int,
    monkeypatch,
):
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    routed[0, 0, 0, 0] = bad_expert_id
    engine = _fake_engine(routed, num_moe_experts=4)
    engine._r3_router_groups = {0: [object()]}
    engine._r3_local_moe_indices = {0: [0]}
    monkeypatch.setattr(
        "areal.engine.megatron_engine.mpu.get_context_parallel_world_size", lambda: 1
    )
    cu = torch.tensor([0, 4], dtype=torch.int32)
    mb_list = _fake_mb_list(batch_size=1)
    mb_list.mbs[0]["cu_seqlens"] = cu
    context = engine._prepare_r3_forward_context(mb_list)

    with pytest.raises(R3Error, match="outside Megatron MoE range"):
        engine._begin_r3_microbatch_replay(
            context,
            vp_stage=0,
            mb_idx=0,
            forward_only=True,
            sequence_parallel=False,
        )


def test_prepare_r3_forward_context_records_batch_validity_stats():
    routed = torch.ones(3, 4, 2, 2, dtype=torch.int32)
    valid = torch.tensor([True, False, True])
    engine = _fake_engine(routed, routing_valid=valid)
    mbs = [
        {"cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32)},
        {"cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)},
    ]
    mb_list = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(n_mbs=1),
        forward_indices=[2, 0, 1],
        mbs=mbs,
        padded_mbs=mbs,
        old_cu_seqlens_list=None,
        group_lens=[8, 4],
        padding_lengths=[2, 0],
        padded_to_lengths=[10, 4],
    )

    context = engine._prepare_r3_forward_context(mb_list)

    assert context["valid_mbs"][0].tolist() == [True, True]
    assert context["valid_mbs"][1].tolist() == [False]
    assert context["real_tokens_by_mb"] == [8, 4]
    stats = context["stats"]
    assert stats["batches_with_side_channel"] == 1
    assert stats["logical_microbatches"] == 2
    assert stats["samples_total"] == 3
    assert stats["routing_valid_samples"] == 2
    assert stats["routing_invalid_samples"] == 1
    assert stats["routing_valid_fraction"] == pytest.approx(2 / 3)
    assert stats["tokens_real"] == 12
    assert stats["tokens_padded"] == 14
    assert stats["tokens_padding"] == 2


def test_r3_microbatch_permutation_trims_padding_before_copy():
    """Each CPU microbatch keeps its own length and the engine's row order."""
    routed = torch.arange(3 * 8 * 2 * 2, dtype=torch.int32).reshape(3, 8, 2, 2)
    engine = _fake_engine(routed)
    mbs = [
        {"cu_seqlens": torch.tensor([0, 3, 5])},
        {"cu_seqlens": torch.tensor([0, 1])},
    ]
    mb_list = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(n_mbs=1),
        forward_indices=[2, 0, 1],
        mbs=mbs,
        padded_mbs=mbs,
        old_cu_seqlens_list=None,
        group_lens=[5, 1],
        padding_lengths=[0, 0],
        padded_to_lengths=[5, 1],
    )
    context = engine._prepare_r3_forward_context(mb_list)
    for actual, expected in zip(
        context["routed_mbs"], [routed[[2, 0], :3], routed[[1], :1]], strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_begin_r3_microbatch_replay_counts_no_router_stage():
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed)
    engine._r3_router_groups = {0: []}
    context = engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))

    replay = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        forward_only=True,
        sequence_parallel=False,
    )

    assert replay is None
    assert context["stats"]["mode_no_router_microbatches"] == 1
    assert context["stats"]["no_router_real_tokens"] == 1
    assert context["stats"]["router_stage_microbatches"] == 0


def test_begin_r3_microbatch_replay_counts_invalid_record_fallback(monkeypatch):
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed, routing_valid=torch.tensor([False]))
    ref = object()
    engine._r3_router_groups = {0: [ref]}
    context = engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))
    actions = []
    monkeypatch.setattr(
        "areal.engine.megatron_engine.set_router_replay_action",
        lambda refs, action: actions.append((refs, action)),
    )

    replay_refs, mode = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        forward_only=False,
        sequence_parallel=False,
    )

    assert replay_refs == [ref]
    assert mode == "record"
    assert actions == [([ref], "RECORD")]
    stats = context["stats"]
    assert stats["router_stage_microbatches"] == 1
    assert stats["skipped_microbatches"] == 1
    assert stats["invalid_samples"] == 1
    assert stats["skip_invalid_sample"] == 1
    assert stats["mode_record_microbatches"] == 1
    assert stats["record_real_tokens"] == 1


def test_initialize_r3_router_replay_rejects_effective_moe_router_fusion():
    engine = object.__new__(MegatronEngine)
    engine._r3_enabled = True
    engine.model = []
    engine.tf_config = SimpleNamespace(moe_router_fusion=True)

    with pytest.raises(R3Error, match="moe_router_fusion=True"):
        engine._initialize_r3_router_replay()


def test_begin_r3_replay_transfers_only_local_slabs_after_cpu_layout(monkeypatch):
    """Packing must see CPU data; global routing never moves to the target device."""
    from areal.engine import megatron_engine as module
    from areal.engine.r3.layout import prepare_native_replay_slabs

    routed = torch.arange(16, dtype=torch.int32).reshape(1, 4, 2, 2) % 4
    engine = _fake_engine(routed)
    engine.device = torch.device("meta")
    refs = [object(), object()]
    engine._r3_router_groups = {0: refs}
    engine._r3_local_moe_indices = {0: [1, 0]}
    cu = torch.tensor([0, 4], dtype=torch.int32)
    mb_list = _fake_mb_list(batch_size=1)
    mb_list.mbs[0]["cu_seqlens"] = cu
    context = engine._prepare_r3_forward_context(mb_list)
    unreadable_cu = torch.empty_like(cu, device="meta")
    mb_list.mbs[0]["cu_seqlens"] = unreadable_cu
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 1)
    calls = []
    transfers = []
    tensor_to = torch.Tensor.to

    def track_transfer(tensor, *args, **kwargs):
        if args and args[0] == engine.device:
            transfers.append(tensor.clone())
        return tensor_to(tensor, *args, **kwargs)

    def prepare(routes, valid, mb, layers, **kwargs):
        assert routes.device.type == "cpu"
        assert valid.device.type == "cpu"
        assert mb.padded_mb["cu_seqlens"].device.type == "cpu"
        calls.append("prepare")
        return prepare_native_replay_slabs(routes, valid, mb, layers, **kwargs)

    def set_targets(actual_refs, targets):
        targets = list(targets)
        assert actual_refs is refs
        assert len(targets) == 2
        assert targets[0].shape == (4, 2)
        assert targets[0].device.type == "meta"
        assert targets[0].dtype == torch.long
        assert (
            targets[0].untyped_storage()._cdata == targets[1].untyped_storage()._cdata
        )
        calls.append("transfer")

    monkeypatch.setattr(module, "prepare_native_replay_slabs", prepare)
    monkeypatch.setattr(torch.Tensor, "to", track_transfer)
    monkeypatch.setattr(module, "set_target_indices", set_targets)
    monkeypatch.setattr(module, "set_router_replay_action", lambda *args: None)
    result = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        forward_only=True,
        sequence_parallel=False,
    )
    assert result == (refs, "replay")
    assert calls == ["prepare", "transfer"]
    assert len(transfers) == 1
    expected = torch.stack([routed[0, :, 1], routed[0, :, 0]]).long()
    torch.testing.assert_close(transfers[0], expected, rtol=0, atol=0)


def test_finish_r3_forward_only_releases_native_backward_queue():
    """Logprob microbatches must not retain targets for an unused backward."""
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from areal.engine.r3.discovery import NativeRouterReplayRef
    from areal.engine.r3.orchestration import set_router_replay_action

    replay = RouterReplay()
    ref = NativeRouterReplayRef(0, "router", torch.nn.Identity(), replay)
    try:
        replay.set_target_indices(torch.ones(4, 2, dtype=torch.long))
        set_router_replay_action([ref], "REPLAY_FORWARD")
        engine = object.__new__(MegatronEngine)
        engine._finish_r3_microbatch_replay([ref], "replay", forward_only=True)
        assert replay.replay_backward_list == []
        assert replay.target_topk_idx is None
        assert replay.router_replay_action is None
    finally:
        replay.clear_global_router_replay_instances()
