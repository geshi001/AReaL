# SPDX-License-Identifier: Apache-2.0

"""CPU-only contracts for the initial single-controller PD path.

These tests do not launch vLLM, Ray, Awex, or a sandbox. Hardware validation of
Mooncake transfer, APC and weight refresh remains a separate integration task.
"""

import asyncio
import base64
import copy
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from areal.api.cli_args import (
    AgentConfig,
    AwexConfig,
    InferenceEngineConfig,
    PDConfig,
    PDPipelinePoolConfig,
    SchedulingSpec,
    SchedulingStrategy,
    vLLMConfig,
)
from areal.api.io_struct import WeightUpdateMeta
from areal.infra.controller.rollout_controller import (
    RolloutController,
    _RemoteRolloutTaskInput,
)
from areal.infra.pd import (
    VERSION_HEADER,
    PDEndpoint,
    PDTransport,
    build_pd_server_args,
    pd_weight_update_metas,
    pool_vllm_config,
    reserve_kv_ports,
    rollout_backend,
    validate_pd,
)
from areal.trainer.rl_trainer import PPOTrainer
from areal.utils.awex_runtime import prepare_awex_runtime


def _encode_routed_experts(array):
    with io.BytesIO() as buffer:
        np.save(buffer, array, allow_pickle=False)
        return base64.b64encode(buffer.getbuffer()).decode("ascii")


def test_pd_session_round_robin_visits_instances_before_internal_ranks():
    """Each session advances external rank first, independently in P and D."""
    prefill = [PDEndpoint(f"p{i}", 4) for i in range(3)]
    decode = [PDEndpoint(f"d{i}", 4) for i in range(3)]
    transport = PDTransport(prefill, decode)
    expected = [(instance, rank) for rank in range(4) for instance in range(3)]
    for index, (instance, rank) in enumerate(expected):
        plan = transport.plan(index)
        assert (plan.prefill, plan.prefill_dp_rank) == (prefill[instance], rank)
        assert (plan.decode, plan.decode_dp_rank) == (decode[instance], rank)
        assert transport.plan(index + 12) == plan
    asymmetric = PDTransport([PDEndpoint("p", 16)], decode)
    assert [asymmetric.plan(i).prefill_dp_rank for i in range(16)] == list(range(16))
    assert [asymmetric.plan(i).decode for i in range(6)] == decode * 2
    assert [asymmetric.plan(i).decode_dp_rank for i in range(6)] == [0, 0, 0, 1, 1, 1]


@pytest.mark.asyncio
async def test_pd_controller_reserves_global_session_indices_across_groups(pd_config):
    """Group sizes reserve consecutive session slots, not one slot per group."""
    scheduler = Mock()
    controller = RolloutController(Mock(), pd_config.rollout, scheduler)
    controller.workers = [SimpleNamespace(id=f"rollout/{i}") for i in range(3)]
    controller._worker_role = "rollout"
    controller._callback_host = "127.0.0.1"
    controller._callback_port = 8000
    controller._staleness_manager = Mock()
    controller.config.enable_rollout_tracing = False

    async def rpc(worker, method, **kwargs):
        if method == "submit":
            controller._resolve_task_future(kwargs["task_id"])
            return kwargs["task_id"]
        assert method == "wait_for_task"
        return {"accepted": True}

    scheduler.async_call_engine = AsyncMock(side_effect=rpc)
    tasks = [
        _RemoteRolloutTaskInput(i, {}, "test.Workflow", {}, None, group_size=size)
        for i, size in enumerate([4, 1, 8])
    ]
    await asyncio.gather(
        *(controller._create_submit_callback(task)() for task in tasks)
    )
    submissions = [
        call.kwargs
        for call in scheduler.async_call_engine.await_args_list
        if call.args[1] == "submit"
    ]
    assert [call["pd_session_start"] for call in submissions] == [0, 4, 5]
    assert controller._pd_session_idx == 13
    assert controller._staleness_manager.on_rollout_accepted.call_count == 3


@pytest.mark.parametrize("replicas", [1, 3])
@pytest.mark.asyncio
async def test_pd_proxy_replicas_share_full_decode_pool(pd_config, replicas):
    """Every CPU proxy can route sessions to all D instances."""
    pd_config.rollout.agent = AgentConfig(
        agent_cls_path="test.Agent", proxy_replicas_per_worker=replicas
    )
    scheduler = Mock()
    roles = {}
    all_started = asyncio.Event()

    async def fork(job, command):
        assert job.replicas == 2
        assert job.scheduling_strategy.target == "rollout"
        port_base = 10000 + 2 * len(roles)
        roles[job.role] = [
            SimpleNamespace(
                id=f"{job.role}/{i}", ip="127.0.0.1", worker_ports=[port_base + i]
            )
            for i in range(2)
        ]
        if len(roles) == replicas:
            all_started.set()
        # A serial startup cannot pass this barrier.
        await asyncio.wait_for(all_started.wait(), timeout=2)
        return [w.id for w in roles[job.role]]

    scheduler.async_fork_workers = AsyncMock(side_effect=fork)
    scheduler.get_workers.side_effect = lambda role: roles[role]
    scheduler.create_engine = AsyncMock()
    scheduler.async_call_engine = AsyncMock()
    controller = RolloutController(
        SimpleNamespace(__module__="test", __name__="Engine"),
        pd_config.rollout,
        scheduler,
    )
    controller._worker_role = "rollout"
    controller.server_infos = [
        SimpleNamespace(host=f"d{i}", port=8000) for i in range(2)
    ]
    controller.prefill_server_infos = [SimpleNamespace(host="p0", port=8000)]
    controller._pd_server_args = build_pd_server_args(pd_config)
    await controller._async_start_proxy()
    controller._proxy_started = True
    assert len(controller.proxy_workers) == 2 * replicas
    calls = scheduler.async_call_engine.await_args_list
    assert [c.kwargs["addr"] for c in calls if c.kwargs["method"] == "initialize"] == [
        "d0:8000",
        "d1:8000",
    ] * replicas
    assert [
        [endpoint.address for endpoint in c.kwargs["decode"]]
        for c in calls
        if c.kwargs["method"] == "configure_pd"
    ] == [["d0:8000", "d1:8000"]] * (2 * replicas)
    for _ in range(2):
        for slot in range(replicas):
            for rank in range(2):
                assert controller._choose_proxy_addr(rank) == (
                    f"http://127.0.0.1:{10000 + 2 * slot + rank}"
                )
    scheduler.async_call_engine.reset_mock()
    await controller._proxy_collective_rpc_async("set_version", 2)
    assert [
        c.kwargs["worker_id"] for c in scheduler.async_call_engine.await_args_list
    ] == [w.id for w in controller.proxy_workers]
    controller._delete_proxy_workers()
    assert [c.kwargs["role"] for c in scheduler.delete_workers.call_args_list] == list(
        roles
    )
    assert not controller.proxy_workers and not controller.proxy_addrs


def test_proxy_partial_startup_cleans_all_created_roles(pd_config):
    """Failed startup must not leak earlier CPU forks or the failing role."""
    pd_config.rollout.agent = AgentConfig(
        agent_cls_path="test.Agent", proxy_replicas_per_worker=3
    )
    scheduler = Mock()
    finished = set()

    async def fork(job, command):
        if job.role == "proxy-rollout-1":
            raise RuntimeError("fork failed")
        await asyncio.sleep(0.01)
        finished.add(job.role)
        return []

    scheduler.async_fork_workers = AsyncMock(side_effect=fork)
    scheduler.get_workers.return_value = []

    def delete(**kwargs):
        assert finished == {"proxy-rollout", "proxy-rollout-2"}

    scheduler.delete_workers.side_effect = delete
    controller = RolloutController(Mock(), pd_config.rollout, scheduler)
    controller._worker_role = "rollout"
    controller.server_infos = [SimpleNamespace(host="d", port=8000)]
    with pytest.raises(RuntimeError, match="fork failed"):
        controller.start_proxy()
    assert [c.kwargs["role"] for c in scheduler.delete_workers.call_args_list] == [
        "proxy-rollout",
        "proxy-rollout-1",
        "proxy-rollout-2",
    ]
    assert not controller._proxy_started and not controller._created_proxy_roles


@pytest.mark.parametrize("monitored", [False, True])
@pytest.mark.parametrize("role", ["rollout", "eval-rollout"])
def test_pd_monitors_both_pools_and_releases_subscriptions(
    pd_config, monkeypatch, monitored, role
):
    scheduler = Mock()
    roles = [role, f"{role}-prefill"] if role == "rollout" else [role]
    stops = [Mock() if monitored else None for _ in roles]
    scheduler.monitor_worker_failures.side_effect = stops
    controller = RolloutController(Mock(), pd_config.rollout, scheduler)
    controller._async_initialize_pd = AsyncMock()
    controller._async_initialize = AsyncMock()
    controller._configure_pd_clients = AsyncMock()
    controller._start_callback_server = Mock()
    monkeypatch.setattr(
        "areal.infra.controller.rollout_controller.BatchTaskDispatcher.initialize",
        Mock(),
    )
    monkeypatch.setattr(
        "areal.infra.controller.rollout_controller.BatchTaskDispatcher.destroy", Mock()
    )
    reused_servers = (
        {"server_infos": [Mock()], "prefill_server_infos": [Mock()]}
        if role == "eval-rollout"
        else {}
    )
    controller.initialize(
        role, pd_server_args=build_pd_server_args(pd_config), **reused_servers
    )
    try:
        calls = scheduler.monitor_worker_failures.call_args_list
        assert [call.args[0] for call in calls] == roles
        if monitored:
            controller.dispatcher.fail_fast = Mock()
            error = RuntimeError("producer exited")
            calls[-1].args[1](error)
            controller.dispatcher.fail_fast.assert_called_once_with(error)
            with pytest.raises(RuntimeError, match="producer exited"):
                asyncio.run(controller._collective_rpc_async("pause_generation"))
        else:
            assert controller._stop_worker_monitor is None
    finally:
        controller.destroy()
    if monitored:
        for stop in stops:
            stop.assert_called_once()


@pytest.fixture
def pd_config(monkeypatch):
    """An asymmetric 2P/28D configuration using 8 inference + 4 actor nodes."""
    monkeypatch.delenv("AREAL_SPMD_MODE", raising=False)
    spec = SchedulingSpec(env_vars={"AWEX_DESTROY_PG_AFTER_UPDATE": "1"})
    rollout = InferenceEngineConfig(
        pd=PDConfig(
            prefill=PDPipelinePoolConfig(
                backend="vllm:d2t8",
                vllm={
                    "data_parallel_size": 2,
                    "tensor_parallel_size": 4,
                    "enforce_eager": True,
                    "compilation_config": None,
                },
            ),
            decode=PDPipelinePoolConfig(
                backend="vllm:d28t4",
                vllm={"data_parallel_size": 2, "tensor_parallel_size": 2},
            ),
        ),
        scheduling_spec=(spec,),
    )
    return SimpleNamespace(
        rollout=rollout,
        vllm=vLLMConfig(
            model="test-model",
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        ),
        awex=AwexConfig(
            device_backend="npu",
            comm_backend="hccl",
            meta_server_addr="shared-meta:10001",
        ),
        actor=SimpleNamespace(
            backend="megatron:d2p4t2c4",
            _version="v1",
            use_lora=False,
            weight_update_mode="awex",
            scheduling_strategy=SchedulingStrategy(),
            scheduling_spec=(spec,),
        ),
        recover=SimpleNamespace(mode="disabled"),
    )


def test_pd_training_accepts_checkpoint_recovery(pd_config):
    pd_config.recover.mode = "auto"
    validate_pd(pd_config, training=True)


def test_pd_pool_resolution_preserves_common_config_and_explicit_null(pd_config):
    """P can be eager while D inherits graph mode without mutating defaults."""
    original = copy.deepcopy(pd_config.vllm)
    validate_pd(pd_config, training=True)
    args = build_pd_server_args(pd_config)
    assert rollout_backend(pd_config.rollout) == "vllm:d28t4"
    assert args["prefill"]["compilation_config"] is None
    assert args["prefill"]["enforce_eager"] is True
    assert (
        json.loads(args["decode"]["compilation_config"])["cudagraph_mode"]
        == "FULL_DECODE_ONLY"
    )
    assert args["prefill"]["kv_transfer_config"]["kv_role"] == "kv_producer"
    assert args["decode"]["kv_transfer_config"]["kv_role"] == "kv_consumer"
    assert args["decode"]["kv_transfer_config"]["kv_connector_extra_config"] == {
        "prefill": {"dp_size": 2, "tp_size": 4},
        "decode": {"dp_size": 2, "tp_size": 2},
    }
    assert pd_config.vllm == original
    assert pool_vllm_config(pd_config, "prefill").tensor_parallel_size == 4


def test_pd_config_supports_structured_yaml_roundtrip(pd_config):
    """PD pools and vLLM cache options must survive the real config parser."""
    config = OmegaConf.merge(
        OmegaConf.structured(InferenceEngineConfig),
        OmegaConf.to_container(OmegaConf.structured(pd_config.rollout)),
    )
    rollout = OmegaConf.to_object(config)
    assert rollout.pd.prefill.backend == "vllm:d2t8"
    assert rollout.pd.decode.vllm["data_parallel_size"] == 2
    vllm = OmegaConf.merge(
        OmegaConf.structured(vLLMConfig),
        {"model": "test-model", "mamba_cache_mode": "align"},
    )
    assert OmegaConf.to_object(vllm).mamba_cache_mode == "align"


def test_pd_r3_pool_flags_inherit_common_config(pd_config):
    """Both pools capture routing while preserving their distinct TP layouts."""
    pd_config.rollout.return_routed_experts = True
    pd_config.vllm.enable_return_routed_experts = True
    validate_pd(pd_config, training=True)
    args = build_pd_server_args(pd_config)
    assert args["prefill"]["enable_return_routed_experts"] is True
    assert args["decode"]["enable_return_routed_experts"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefill_rows,output_tokens,reason",
    [(3, [31], "stop"), (4, [31, 32], "stop"), (3, [31], "abort"), (3, [], "abort")],
)
async def test_pd_r3_joins_forwarded_token_routes(
    monkeypatch, prefill_rows, output_tokens, reason
):
    """P covers the prefix; D owns the last prompt token, even after an abort."""
    from areal.engine.vllm_remote import VLLMBackend

    p = np.arange(prefill_rows * 4, dtype=np.uint8).reshape(prefill_rows, 2, 2)
    d = np.full((len(output_tokens), 2, 2), 99, dtype=np.uint8)
    prefilled = {
        "choices": [{"token_ids": [999], "routed_experts": _encode_routed_experts(p)}],
        "kv_transfer_params": {"do_remote_prefill": True},
    }
    decoded = {
        "choices": [
            {
                "token_ids": output_tokens,
                "logprobs": {"content": [{"logprob": -0.1}] * len(output_tokens)},
                "finish_reason": reason,
                "routed_experts": _encode_routed_experts(d) if output_tokens else None,
            }
        ]
    }
    send = AsyncMock(side_effect=[prefilled, decoded])
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    sampling = {"stop": ["<end>"], "detokenize": True}
    result = await transport.generate(
        session=None,
        payload={"token_ids": [1, 2, 3, 4], "sampling_params": sampling},
        session_index=0,
        version=0,
        timeout=10,
        return_routed_experts=True,
    )
    p_request, d_request = [call.kwargs["payload"] for call in send.await_args_list]
    import orjson

    assert all(
        call.kwargs["json_loads"] is orjson.loads for call in send.await_args_list
    )
    assert p_request["sampling_params"]["routed_experts_prompt_start"] == 0
    assert p_request["sampling_params"]["detokenize"] is False
    assert "stop" not in p_request["sampling_params"]
    assert d_request["sampling_params"]["detokenize"] is True
    assert d_request["sampling_params"]["stop"] == ["<end>"]
    assert sampling == {"stop": ["<end>"], "detokenize": True}
    assert d_request["sampling_params"]["routed_experts_prompt_start"] == 3
    parsed = VLLMBackend().parse_generation_response(result)
    assert parsed.output_tokens == output_tokens
    if output_tokens:
        assert parsed.routed_experts is result["choices"][0]["routed_experts"]
        np.testing.assert_array_equal(
            parsed.routed_experts, np.concatenate((p[:3], d), axis=0)
        )
    else:
        assert parsed.routed_experts is None


@pytest.mark.parametrize(
    "case,match",
    [
        ("allocation", "allocation must match"),
        ("pipeline", "PP=1"),
        ("transport", "Megatron.*Awex"),
        ("pool_awex", "one shared awex"),
    ],
)
def test_pd_validation_rejects_unsupported_config_before_launch(pd_config, case, match):
    """Unsupported physical layouts and update protocols fail before allocation."""
    if case == "allocation":
        pd_config.rollout.pd.prefill.vllm["tensor_parallel_size"] = 2
    elif case == "pipeline":
        pd_config.rollout.pd.prefill.vllm.update(
            tensor_parallel_size=2, pipeline_parallel_size=2
        )
    elif case == "transport":
        pd_config.actor.weight_update_mode = "xccl"
    else:
        pd_config.rollout.pd.prefill.awex["meta_server_addr"] = "p-meta:10001"
    with pytest.raises(ValueError, match=match):
        validate_pd(pd_config, training=True)


@pytest.mark.parametrize("destroy_pg", ["0", "1"])
def test_pd_separation_uses_shared_fleet(pd_config, destroy_pg):
    """One session covers asymmetric P/D replicas on separate devices."""
    for engine in (pd_config.actor, pd_config.rollout):
        engine.scheduling_spec[0].env_vars["AWEX_DESTROY_PG_AFTER_UPDATE"] = destroy_pg
    validate_pd(pd_config, training=True)
    (meta,) = pd_weight_update_metas(pd_config)
    assert meta.meta_server_addr == "shared-meta:10001"
    assert meta.comm_backend == "hccl"
    assert meta.reader_world_sizes == [8, 8] + [4] * 28
    assert not meta.enable_colocate_mode
    assert meta.pd_pool is None
    assert meta.with_version(7).reader_world_sizes == meta.reader_world_sizes


@pytest.mark.parametrize("destroy_pg", ["0", "1"])
def test_pd_colocation_validation_and_disjoint_parent_selection(pd_config, destroy_pg):
    """The union of P/D readers covers actors in one IPC/HCCL domain."""
    pd_config.scheduler = SimpleNamespace(type="ray")
    pd_config.enable_offload = True
    pd_config.vllm.enable_sleep_mode = True
    pd_config.actor.backend = "megatron:d1p1t128"
    pd_config.rollout.scheduling_strategy = SchedulingStrategy(
        type="colocation", target="actor"
    )
    pd_config.awex.enable_colocate_mode = True
    for engine in (pd_config.actor, pd_config.rollout):
        engine.scheduling_spec[0].env_vars["AWEX_DESTROY_PG_AFTER_UPDATE"] = destroy_pg
    validate_pd(pd_config, training=True)
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    assert controller._pd_target_worker_indices(prefill=True) == list(range(16))
    assert controller._pd_target_worker_indices(prefill=False) == list(range(16, 128))
    (meta,) = pd_weight_update_metas(pd_config)
    assert meta.pd_pool is None
    assert sum(meta.reader_world_sizes) == 128
    assert meta.enable_colocate_mode


@pytest.mark.asyncio
async def test_pd_shared_awex_updates_both_reader_types(pd_config):
    """Both pools enter the same transaction with distinct external engine IDs."""
    from areal.engine.vllm_remote import VLLMBackend

    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    controller.prefill_workers = [Mock() for _ in range(3)]
    controller._prefill_rpc = AsyncMock()
    controller._collective_rpc_async = AsyncMock()
    meta = WeightUpdateMeta(type="awex", reader_world_sizes=[32] * 5)
    await controller.update_weights_from_awex(meta, step_id=2)
    p_meta = controller._prefill_rpc.call_args.kwargs["meta"]
    d_meta = controller._collective_rpc_async.call_args.kwargs["meta"]
    p = (
        VLLMBackend()
        .build_awex_init_request(p_meta, engine_rank=0, num_engines=3)
        .payload
    )
    d = (
        VLLMBackend()
        .build_awex_init_request(d_meta, engine_rank=1, num_engines=2)
        .payload
    )
    assert (p["engine_rank"], d["engine_rank"]) == (0, 4)
    assert p["num_engines"] == d["num_engines"] == 5
    assert p["reader_world_sizes"] == d["reader_world_sizes"] == [32] * 5


@pytest.mark.parametrize("fault", ["coverage", "sleep", "offload"])
def test_pd_colocation_rejects_unsafe_memory_layout(pd_config, fault):
    """Reject missing shared devices and missing offload capabilities early."""
    pd_config.scheduler = SimpleNamespace(type="ray")
    pd_config.enable_offload = fault != "offload"
    pd_config.vllm.enable_sleep_mode = fault != "sleep"
    pd_config.actor.backend = (
        "megatron:d1p1t64" if fault == "coverage" else "megatron:d1p1t128"
    )
    pd_config.rollout.scheduling_strategy = SchedulingStrategy(
        type="colocation", target="actor"
    )
    with pytest.raises(ValueError, match="cover the actor|offload and vLLM sleep"):
        validate_pd(pd_config, training=True)


def test_pd_pool_limits_do_not_override_connector_block_size_support(pd_config):
    """Engine capacity and connector-supported block ratios need not be equal."""
    pd_config.rollout.pd.prefill.vllm["max_model_len"] = 131072
    pd_config.rollout.pd.decode.vllm["max_model_len"] = 65536
    pd_config.rollout.pd.prefill.vllm["block_size"] = 32
    pd_config.rollout.pd.decode.vllm["block_size"] = 16
    validate_pd(pd_config, training=True)
    args = build_pd_server_args(pd_config)
    assert args["prefill"]["max_model_len"] == 131072
    assert args["decode"]["max_model_len"] == 65536
    assert args["prefill"]["block_size"] == 32
    assert args["decode"]["block_size"] == 16


def test_pd_kv_ports_reserve_the_entire_dp_tp_span(monkeypatch):
    """Ascend handshake offsets cover every TP rank, not just each DP rank."""
    sockets = [Mock() for _ in range(8)]
    factory = Mock(side_effect=sockets)
    monkeypatch.setattr("areal.infra.pd.socket.socket", factory)
    monkeypatch.setattr(
        "areal.infra.pd.find_free_ports", lambda count, **kwargs: [20000]
    )
    args = {
        "data_parallel_size": 2,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "kv_transfer_config": {"kv_role": "kv_producer"},
    }
    reserved = reserve_kv_ports(args)
    assert reserved == sockets
    assert json.loads(args["kv_transfer_config"])["kv_port"] == 20000
    for offset, sock in enumerate(sockets):
        sock.bind.assert_called_once_with(("0.0.0.0", 20000 + offset))
        sock.close.assert_not_called()


def test_pd_shared_fleet_starts_one_meta_server(pd_config, monkeypatch):
    """Default separation PD follows the shared runtime lifecycle."""
    pd_config.awex.meta_server_addr = "auto"
    monkeypatch.delenv("AREAL_AWEX_META_SERVER_ADDR", raising=False)
    monkeypatch.delenv("AWEX_META_SERVER_ADDR", raising=False)
    start = Mock(return_value=("shared-meta", 1234))
    stop = Mock(return_value=True)
    monkeypatch.setattr(
        "areal.utils.awex_runtime._import_meta_server_fns", lambda: (start, stop)
    )
    handle = prepare_awex_runtime(pd_config)
    (meta,) = pd_weight_update_metas(pd_config)
    assert handle.meta_server_addr == meta.meta_server_addr == "shared-meta:1234"
    start.assert_called_once()
    handle.close()
    stop.assert_called_once()


@pytest.mark.asyncio
async def test_pd_transport_relays_kv_but_returns_only_decode_tokens(monkeypatch):
    """No P token duplication or retokenization; sampling budget stays on D."""
    transport = PDTransport([PDEndpoint("p:1", 2)], [PDEndpoint("d:2", 2)])
    transfer = {
        "do_remote_prefill": True,
        "remote_request_id": "p-export",
        "remote_block_ids": [[1]],
    }
    decoded = {"choices": [{"token_ids": [31, 32], "finish_reason": "stop"}]}
    send = AsyncMock(side_effect=[{"kv_transfer_params": transfer}, decoded])
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    payload = {
        "request_id": "original",
        "token_ids": [10, 20],
        "sampling_params": {"max_tokens": 8},
        "stream": False,
    }
    original = copy.deepcopy(payload)
    result = await transport.generate(
        session=None, payload=payload, session_index=3, version=3, timeout=10
    )
    assert result is decoded
    p, d = [call.kwargs for call in send.await_args_list]
    assert "json_loads" not in p and "json_loads" not in d
    assert "detokenize" not in p["payload"]["sampling_params"]
    assert p["payload"]["token_ids"] == d["payload"]["token_ids"] == [10, 20]
    assert (
        p["payload"]["token_ids"] is d["payload"]["token_ids"] is payload["token_ids"]
    )
    assert p["payload"]["sampling_params"] is not payload["sampling_params"]
    assert d["payload"]["sampling_params"] is not payload["sampling_params"]
    assert p["payload"]["sampling_params"] is not d["payload"]["sampling_params"]
    assert p["payload"]["sampling_params"]["max_tokens"] == 1
    assert d["payload"]["sampling_params"]["max_tokens"] == 8
    assert (
        d["payload"]["sampling_params"]["extra_args"]["kv_transfer_params"] == transfer
    )
    assert p["payload"]["request_id"] != d["payload"]["request_id"]
    assert p["headers"][VERSION_HEADER] == d["headers"][VERSION_HEADER] == "3"
    assert (
        p["headers"]["X-data-parallel-rank"]
        == d["headers"]["X-data-parallel-rank"]
        == "1"
    )
    assert p["max_retries"] == d["max_retries"] == 1
    assert payload == original
    assert transport.plan(0) == transport.plan(0)
    metrics = result["metrics"]
    assert metrics["pd_session_index"] == 3
    assert metrics["pd_prefill_request_id"] == p["payload"]["request_id"]
    assert metrics["pd_decode_request_id"] == d["payload"]["request_id"]
    assert metrics["pd_kv_remote_request_id"] == "p-export"
    assert "pd_prefill_metrics" not in metrics
    assert "pd_prefill_usage" not in metrics
    assert "pd_prefill_response_id" not in metrics
    assert "pd_decode_response_id" not in metrics
    assert "pd_kv_transfer_id" not in metrics
    assert "pd_kv_remote_block_ids" not in metrics


@pytest.mark.asyncio
@pytest.mark.parametrize("id_key", ["id", "request_id"])
async def test_pd_transport_preserves_prefill_metrics_and_native_ids(
    monkeypatch, id_key
):
    """Native P metrics and connector IDs survive without altering D semantics."""
    from areal.engine.vllm_remote import VLLMBackend

    p_metrics = {
        "queue_time_ms": 120,
        "prefill_time_ms": 350,
        "cached_prompt_tokens": 0,
        "engine_scheduled_ts_monotonic_s": 20.0,
        "engine_first_token_ts_monotonic_s": 20.35,
    }
    p_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 1,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    transfer = {
        "do_remote_prefill": True,
        "remote_request_id": "generate-tokens-pd-p-native-engine-0",
        "remote_engine_id": "p-engine-dp0",
        "transfer_id": "connector-transfer-1",
        "remote_block_ids": [[1, 2, 3]],
    }
    prefilled = {
        id_key: "generate-tokens-pd-p-native",
        "metrics": p_metrics,
        "usage": p_usage,
        "kv_transfer_params": transfer,
    }
    original_prefilled = copy.deepcopy(prefilled)
    decoded = {
        id_key: "generate-tokens-pd-d-native",
        "choices": [
            {
                "token_ids": [31, 32],
                "finish_reason": "stop",
                "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2},
        "metrics": {"queue_time_ms": 2, "prefill_time_ms": 3},
    }
    send = AsyncMock(side_effect=[prefilled, decoded])
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])

    result = await transport.generate(
        session=None,
        payload={"token_ids": [10], "sampling_params": {"max_tokens": 8}},
        session_index=0,
        version=3,
        timeout=10,
    )
    metrics = result["metrics"]
    parsed = VLLMBackend().parse_generation_response(result)

    assert metrics["queue_time_ms"] == 2
    assert metrics["prefill_time_ms"] == 3
    assert metrics["pd_prefill_metrics"] == p_metrics
    assert metrics["pd_prefill_usage"] == p_usage
    assert metrics["pd_prefill_response_id"] == prefilled[id_key]
    assert metrics["pd_decode_response_id"] == decoded[id_key]
    assert metrics["pd_kv_remote_request_id"] == transfer["remote_request_id"]
    assert metrics["pd_kv_remote_engine_id"] == transfer["remote_engine_id"]
    assert metrics["pd_kv_transfer_id"] == transfer["transfer_id"]
    assert metrics["pd_prefill_request_id"] == f"pd-p-{metrics['pd_segment_id']}"
    assert metrics["pd_decode_request_id"] == f"pd-d-{metrics['pd_segment_id']}"
    assert metrics["pd_prefill_http_ms"] >= 0
    assert metrics["pd_decode_http_ms"] >= 0
    assert parsed.timing["pd_prefill_metrics"] == p_metrics
    assert parsed.timing["pd_prefill_usage"] == p_usage
    assert parsed.output_tokens == [31, 32]
    assert parsed.timing["completion_tokens"] == 2
    assert prefilled == original_prefilled
    assert metrics["pd_prefill_metrics"] is not p_metrics
    assert metrics["pd_prefill_usage"] is not p_usage
    assert "remote_block_ids" not in json.dumps(metrics)
    assert "pd_kv_transfer_ms" not in metrics


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {},
        {
            "areal_pd_stale": True,
            "choices": [{"finish_reason": "abort", "token_ids": []}],
        },
        {
            "areal_pd_stale": True,
            "request_id": "stale-p-response",
            "metrics": {"queue_time_ms": 0},
            "choices": [{"finish_reason": "abort", "token_ids": []}],
        },
    ],
)
async def test_pd_transport_never_submits_decode_without_current_kv(
    monkeypatch, response
):
    """A stale version retries through the engine; missing KV is an error."""
    send = AsyncMock(return_value=response)
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    kwargs = dict(
        session=None,
        payload={"sampling_params": {}},
        session_index=0,
        version=1,
        timeout=10,
    )
    if response:
        assert await transport.generate(**kwargs) is response
        metrics = response["metrics"]
        assert metrics["pd_prefill_request_id"].startswith("pd-p-")
        assert "pd_decode_request_id" not in metrics
        assert "pd_decode_response_id" not in metrics
        assert "pd_decode_http_ms" not in metrics
        if response.get("request_id"):
            assert metrics["pd_prefill_response_id"] == "stale-p-response"
            assert metrics["pd_prefill_metrics"] == {"queue_time_ms": 0}
    else:
        with pytest.raises(RuntimeError, match="KV transfer metadata"):
            await transport.generate(**kwargs)
    assert send.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("r3", [False, True])
async def test_pd_interrupted_generation_keeps_token_logprob_version_alignment(
    monkeypatch,
    r3,
):
    """A D segment resumes with exact accepted IDs under the new version."""
    from areal.api.cli_args import GenerationHyperparameters
    from areal.api.io_struct import ModelRequest
    from areal.engine.vllm_remote import VLLMBackend
    from areal.infra import remote_inf_engine
    from areal.infra.pd import SESSION_INDEX_KEY

    engine = remote_inf_engine.RemoteInfEngine(
        InferenceEngineConfig(return_routed_experts=r3), VLLMBackend()
    )
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    engine._pd_transport = transport
    requests = []
    first_routes = np.arange(12, dtype=np.uint8).reshape(3, 2, 2)
    second_routes = np.full((4, 2, 2), 99, dtype=np.uint8)

    async def generate(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        first = len(requests) == 1
        engine.set_version(1)
        return {
            "choices": [
                {
                    "finish_reason": "abort" if first else "stop",
                    "token_ids": [11, 12] if first else [13],
                    "logprobs": {
                        "content": [
                            {"logprob": p} for p in ([-0.1, -0.2] if first else [-0.3])
                        ]
                    },
                    "routed_experts": (
                        _encode_routed_experts(first_routes if first else second_routes)
                        if r3
                        else None
                    ),
                }
            ]
        }

    monkeypatch.setattr(transport, "generate", generate)
    monkeypatch.setattr(
        remote_inf_engine.workflow_context,
        "get_aiohttp_session",
        AsyncMock(return_value=None),
    )
    response = await engine.agenerate(
        ModelRequest(
            input_ids=[1, 2],
            metadata={SESSION_INDEX_KEY: 23},
            gconfig=GenerationHyperparameters(max_tokens=16, max_new_tokens=5),
        )
    )
    assert requests[1]["payload"]["token_ids"] == [1, 2, 11, 12]
    assert requests[1]["payload"]["sampling_params"]["max_tokens"] == 3
    assert [r["version"] for r in requests] == [0, 1]
    assert [r["session_index"] for r in requests] == [23, 23]
    assert response.input_tokens == [1, 2]
    assert response.output_tokens == [11, 12, 13]
    assert response.output_logprobs == [-0.1, -0.2, -0.3]
    assert response.output_versions == [0, 0, 1]
    assert [r["return_routed_experts"] for r in requests] == [r3, r3]
    if r3:
        np.testing.assert_array_equal(
            response.routed_experts,
            np.concatenate((first_routes, second_routes[3:]), axis=0),
        )


@pytest.mark.asyncio
async def test_pd_prefill_abort_drops_transport_token_without_submitting_decode(
    monkeypatch,
):
    """Interrupted P work retries without leaking its one transport token."""
    send = AsyncMock(
        return_value={
            "choices": [
                {
                    "finish_reason": "abort",
                    "token_ids": [17],
                    "logprobs": {"content": [{"logprob": -0.5}]},
                }
            ],
        }
    )
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    result = await transport.generate(
        session=None,
        payload={"sampling_params": {}},
        session_index=0,
        version=0,
        timeout=10,
    )
    assert result["choices"] == [
        {"finish_reason": "abort", "token_ids": [], "logprobs": {"content": []}}
    ]
    assert send.await_count == 1


@pytest.mark.asyncio
async def test_pd_transport_decode_stale_retains_prefill_observations(monkeypatch):
    """A D version fence must not discard P work or invent a native D ID."""
    send = AsyncMock(
        side_effect=[
            {
                "metrics": {"prefill_time_ms": 20},
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "remote_request_id": "p-export",
                },
            },
            {"areal_pd_stale": True, "choices": [{"finish_reason": "abort"}]},
        ]
    )
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    result = await transport.generate(
        session=None,
        payload={"sampling_params": {}},
        session_index=0,
        version=0,
        timeout=10,
    )
    metrics = result["metrics"]
    assert result["areal_pd_stale"]
    assert metrics["pd_prefill_metrics"] == {"prefill_time_ms": 20}
    assert metrics["pd_decode_request_id"].startswith("pd-d-")
    assert "pd_decode_response_id" not in metrics
    assert "prefill_time_ms" not in metrics


@pytest.mark.asyncio
async def test_pd_transport_resubmitted_segments_keep_distinct_correlation_ids(
    monkeypatch,
):
    """Repeated logical requests have fresh P/D and connector identities."""
    responses = []
    for index in range(2):
        responses.extend(
            [
                {
                    "metrics": {"cached_prompt_tokens": index * 10},
                    "kv_transfer_params": {
                        "do_remote_prefill": True,
                        "remote_request_id": f"p-export-{index}",
                    },
                },
                {"choices": [{"finish_reason": "abort" if index == 0 else "stop"}]},
            ]
        )
    send = AsyncMock(side_effect=responses)
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", send)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    results = []
    for _ in range(2):
        results.append(
            await transport.generate(
                session=None,
                payload={"sampling_params": {}},
                session_index=0,
                version=0,
                timeout=10,
            )
        )
    for key in ("pd_segment_id", "pd_prefill_request_id", "pd_decode_request_id"):
        assert results[0]["metrics"][key] != results[1]["metrics"][key]
    for index, result in enumerate(results):
        assert result["metrics"]["pd_kv_remote_request_id"] == f"p-export-{index}"
        assert result["metrics"]["pd_prefill_metrics"] == {
            "cached_prompt_tokens": index * 10
        }
    assert send.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["prefill", "handoff", "decode", "timeout"])
async def test_pd_cancel_finishes_export_handoff_before_propagating(monkeypatch, phase):
    """Cancellation must not abandon P exports or an owned D receive."""
    entered = asyncio.Event()
    interrupted = asyncio.Event()
    calls = []
    transfer = {"do_remote_prefill": True, "remote_request_id": "p-export"}

    async def request(**kwargs):
        calls.append(kwargs)
        if kwargs["endpoint"] == "/areal_pd/interrupt":
            if kwargs["addr"] not in generation:
                return {"interrupted": True}
            assert kwargs["payload"]["request_ids"] == [
                generation[kwargs["addr"]]["request_id"]
            ]
            interrupted.set()
            return {"interrupted": True}
        body = kwargs["payload"]
        generation[kwargs["addr"]] = body
        if kwargs["addr"] == "p:1":
            if phase in ("prefill", "handoff", "timeout"):
                entered.set()
                await interrupted.wait()
                interrupted.clear()
            if phase == "prefill":
                return {"choices": [{"finish_reason": "abort"}]}
            return {"kv_transfer_params": transfer}
        assert body["sampling_params"]["extra_args"]["kv_transfer_params"] == transfer
        if phase == "decode":
            entered.set()
        await interrupted.wait()
        return {"choices": [{"finish_reason": "abort"}]}

    generation = {}
    monkeypatch.setattr("areal.infra.pd.arequest_with_retry", request)
    transport = PDTransport([PDEndpoint("p:1", 1)], [PDEndpoint("d:2", 1)])
    task = asyncio.create_task(
        transport.generate(
            session=None,
            payload={"sampling_params": {}},
            session_index=0,
            version=0,
            timeout=0.02 if phase == "timeout" else 2,
        )
    )
    await entered.wait()
    if phase != "timeout":
        task.cancel()
    with pytest.raises(TimeoutError if phase == "timeout" else asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert set(generation) == ({"p:1"} if phase == "prefill" else {"p:1", "d:2"})
    assert any(c["endpoint"] == "/areal_pd/interrupt" for c in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("pd_enabled", [False, True])
async def test_proxy_session_routing_metadata_only_applies_to_pd(
    monkeypatch, pd_enabled
):
    """Turns share a PD routing identity without modifying normal metadata."""
    from areal.experimental.openai.proxy import proxy_rollout_server as server
    from areal.experimental.openai.proxy.server import SessionData, StartSessionRequest
    from areal.infra.pd import SESSION_INDEX_KEY, SESSION_KEY

    session = SessionData(
        session_id="session",
        start_request=StartSessionRequest(task_id="session", request_id="creation"),
        pd_session_index=23,
        metadata={"generation_args": {"max_completion_tokens": 8}},
    )
    monkeypatch.setattr(server, "_engine", SimpleNamespace(pd_enabled=pd_enabled))
    monkeypatch.setattr(server, "_openai_client", object())
    monkeypatch.setattr(server, "_session_cache", {"session": session})
    monkeypatch.setattr(server, "_message_preprocessors", [])
    received = []

    async def create(
        *,
        messages,
        metadata,
        max_completion_tokens,
        areal_cache,
        temperature=None,
        top_p=None,
    ):
        received.append(metadata)
        return "ok"

    metadata = {"custom": "value"}
    for _ in range(2):
        await server._call_client_create(
            create,
            {"messages": [{"role": "user", "content": "task"}], "metadata": metadata},
            session_id="session",
        )
    expected = (
        {**metadata, SESSION_KEY: "session/creation", SESSION_INDEX_KEY: 23}
        if pd_enabled
        else metadata
    )
    assert received == [expected, expected]
    assert metadata == {"custom": "value"}
    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
async def test_pd_controller_drains_prefill_before_decode_and_updates_shared_fleet(
    pd_config,
):
    """D must accept the last P exports before either pool updates weights."""
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    calls = []
    pending_exports = 1
    decode_frozen = False

    async def p(method, **kwargs):
        nonlocal pending_exports
        calls.append(("p", method, kwargs))
        if kwargs.get("operation") == "quiesce":
            assert not decode_frozen
            await asyncio.sleep(0.01)
            pending_exports = 0

    async def d(method, **kwargs):
        nonlocal decode_frozen
        calls.append(("d", method, kwargs))
        if kwargs.get("operation") == "quiesce":
            assert pending_exports == 0
            decode_frozen = True

    controller._prefill_rpc = p
    controller._collective_rpc_async = d
    await controller.pause_generation()
    assert [
        (pool, kwargs["operation"])
        for pool, _, kwargs in calls
        if kwargs["operation"] != "interrupt"
    ] == [
        ("p", "freeze"),
        ("p", "quiesce"),
        ("d", "quiesce"),
    ]
    assert any(
        pool == "d" and kwargs["operation"] == "interrupt" for pool, _, kwargs in calls
    )
    calls.clear()
    controller.prefill_workers = [Mock()]
    await controller.update_weights_from_awex(
        WeightUpdateMeta(type="awex", reader_world_sizes=[8, 4])
    )
    assert [(pool, method) for pool, method, _ in calls] == [
        ("p", "update_weights_from_awex"),
        ("d", "update_weights_from_awex"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["publish_pd_version", "continue_generation"])
async def test_pd_publication_and_resume_overlap_pool_rpcs(pd_config, method):
    """Already-quiescent P/D pools need no serialized control round trips."""
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    started = {role: asyncio.Event() for role in ("p", "d")}

    async def call(role, other, rpc, **kwargs):
        if method == "publish_pd_version":
            assert rpc == "pd_control"
            assert kwargs["operation"] == "version" and kwargs["version"] == 2
        else:
            assert rpc == "continue_generation"
        started[role].set()
        await started[other].wait()

    controller._prefill_rpc = lambda rpc, **kw: call("p", "d", rpc, **kw)
    controller._collective_rpc_async = lambda rpc, **kw: call("d", "p", rpc, **kw)
    async with asyncio.timeout(2):
        if method == "publish_pd_version":
            await controller.publish_pd_version(2)
        else:
            await controller.continue_generation()


@pytest.mark.asyncio
async def test_pd_prefill_workers_have_no_workflow_executor(pd_config):
    """P creates inference-only engines with pool-local Awex receiver indices."""
    workers = [SimpleNamespace(id=f"rollout-prefill/{rank}") for rank in range(2)]
    scheduler = Mock()
    scheduler.get_workers.return_value = workers
    scheduler.create_engine = AsyncMock()

    async def call(worker_id, method, **kwargs):
        if method == "prepare_pd_server_args":
            return kwargs["server_args"]
        if method == "launch_server":
            return SimpleNamespace(host="p-host", port=10000)

    scheduler.async_call_engine = AsyncMock(side_effect=call)
    engine_class = SimpleNamespace(__module__="test", __name__="FakeEngine")
    controller = RolloutController(engine_class, pd_config.rollout, scheduler)
    controller._worker_role = "rollout"
    await controller._async_initialize_prefill(
        build_pd_server_args(pd_config)["prefill"]
    )
    assert len(controller.prefill_server_infos) == 2
    assert controller.workers == []
    initializations = [
        call.kwargs
        for call in scheduler.async_call_engine.await_args_list
        if call.kwargs.get("method") == "initialize"
    ]
    assert [call["engine_rank"] for call in initializations] == [0, 1]
    assert all(
        call["inference_only"] and call["num_engines"] == 2 for call in initializations
    )
    assert all(
        call.kwargs["config"].pd is None
        for call in scheduler.create_engine.await_args_list
    )


@pytest.mark.asyncio
async def test_pd_pool_initialization_overlaps_warmup(pd_config):
    """Neither pool must wait for the other pool's server warmup to finish."""
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    controller._pd_server_args = {"prefill": {"pool": "p"}, "decode": {"pool": "d"}}
    p_started, d_started = asyncio.Event(), asyncio.Event()
    job = object()

    async def prefill(server_args):
        assert server_args == {"pool": "p"}
        p_started.set()
        await d_started.wait()

    async def decode(actual_job, server_args, server_infos, **kwargs):
        assert actual_job is job
        assert server_args == {"pool": "d"}
        assert server_infos is None
        assert kwargs == {"train_data_parallel_size": 1}
        d_started.set()
        await p_started.wait()

    controller._async_initialize_prefill = prefill
    controller._async_initialize = decode
    async with asyncio.timeout(2):
        await controller._async_initialize_pd(job, train_data_parallel_size=1)
    assert p_started.is_set() and d_started.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_pool", ["prefill", "decode"])
async def test_pd_initialization_joins_sibling_cancellation_before_rollback(
    pd_config, failing_pool
):
    """A failed pool cannot keep launching servers after rollback starts."""
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    controller._pd_server_args = {"prefill": {}, "decode": {}}
    started = {pool: asyncio.Event() for pool in ("prefill", "decode")}
    sibling_stopped = asyncio.Event()

    async def initialize(pool):
        started[pool].set()
        try:
            await started["decode" if pool == "prefill" else "prefill"].wait()
            if pool == failing_pool:
                raise RuntimeError("pool startup failed")
            await asyncio.Future()
        finally:
            if pool != failing_pool:
                sibling_stopped.set()

    async def prefill(*args, **kwargs):
        await initialize("prefill")

    async def decode(*args, **kwargs):
        await initialize("decode")

    controller._async_initialize_prefill = prefill
    controller._async_initialize = decode
    async with asyncio.timeout(2):
        with pytest.raises(ExceptionGroup) as exc:
            await controller._async_initialize_pd(object())
    assert isinstance(exc.value.exceptions[0], RuntimeError)
    assert sibling_stopped.is_set()


@pytest.mark.parametrize(
    "metadata,manages_generation",
    [
        ({}, True),
        ({"pd_pool": "prefill"}, False),
        ({"reader_world_sizes": [16, 16]}, False),
        ({"enable_colocate_mode": True}, False),
    ],
)
def test_awex_engine_leaves_pd_generation_control_to_trainer(
    monkeypatch, metadata, manages_generation
):
    """Shared separation must not resume generation before version publication."""
    pytest.importorskip("megatron.core")
    from areal.engine import megatron_engine

    meta = WeightUpdateMeta(
        type="awex",
        meta_server_addr="shared-meta:1234",
        comm_backend="hccl",
        version=7,
        **metadata,
    )
    writer = Mock()
    rollout = Mock()
    engine = SimpleNamespace(
        _awex_writers={meta.meta_server_addr: writer},
        rollout_engine=rollout,
        cpu_group=object(),
    )
    monkeypatch.setattr(megatron_engine.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(megatron_engine.dist, "barrier", Mock())
    monkeypatch.setattr(megatron_engine.current_platform, "synchronize", Mock())
    megatron_engine.MegatronEngine._update_weights_from_awex(engine, meta)
    assert rollout.pause_generation.call_count == int(manages_generation)
    assert rollout.continue_generation.call_count == int(manages_generation)
    rollout.update_weights_from_awex.return_value.result.assert_called_once()
    writer.write_weights.assert_called_once()


def test_pd_weight_update_failure_never_publishes_or_resumes():
    """A failed fleet update must leave generation paused at the old version."""
    trainer = object.__new__(PPOTrainer)
    trainer._pd_colocated_asleep = False
    trainer._should_offload_rollout = False
    trainer._pd_weight_update_metas = [
        WeightUpdateMeta(type="awex", reader_world_sizes=[8, 4]),
    ]
    trainer.rollout = Mock()
    trainer.actor = Mock()
    trainer.actor.update_weights.side_effect = RuntimeError("fleet failed")
    trainer.eval_rollout = None
    with pytest.raises(RuntimeError, match="fleet failed"):
        trainer._update_rollout_weights(2)
    trainer.rollout.pause_generation.assert_called_once()
    trainer.rollout.publish_pd_version.assert_not_called()
    trainer.rollout.continue_generation.assert_not_called()


def test_pd_weight_update_publishes_after_shared_fleet_before_resume():
    """Both workflow clients and the physical servers see the committed version."""
    events = []
    trainer = object.__new__(PPOTrainer)
    trainer._pd_colocated_asleep = False
    trainer._should_offload_rollout = False
    trainer._pd_weight_update_metas = [
        WeightUpdateMeta(type="awex", reader_world_sizes=[8, 4]),
    ]
    trainer.actor = SimpleNamespace(
        update_weights=lambda meta: events.append(("update", meta.version))
    )
    trainer.rollout = SimpleNamespace(
        pause_generation=lambda: events.append("pause"),
        publish_pd_version=lambda version: events.append(("publish", version)),
        set_version=lambda version: events.append(("clients", version)),
        continue_generation=lambda: events.append("resume"),
    )
    trainer.eval_rollout = SimpleNamespace(
        set_version=lambda version: events.append(("eval", version))
    )
    trainer._update_rollout_weights(2)
    assert events == [
        "pause",
        ("update", 2),
        ("publish", 2),
        ("clients", 2),
        ("eval", 2),
        "resume",
    ]


@pytest.mark.parametrize("already_asleep", [False, True])
def test_pd_colocated_update_releases_actor_before_waking_kv(already_asleep):
    """Keep KV released across the fleet update; never sleep the same pages twice."""
    events = []
    trainer = object.__new__(PPOTrainer)
    trainer._should_offload_rollout = True
    trainer._pd_colocated_asleep = already_asleep
    trainer._pd_weight_update_metas = [
        WeightUpdateMeta(type="awex", reader_world_sizes=[32, 16, 16, 16]),
    ]
    trainer.actor = SimpleNamespace(update_weights=lambda meta: events.append("update"))
    trainer.rollout = SimpleNamespace(
        pause_generation=lambda: events.append("quiesce"),
        offload=lambda: events.append("sleep"),
        onload=lambda tags: events.append(("wake", tags)),
        publish_pd_version=lambda version: events.append("publish"),
        set_version=lambda version: events.append("clients"),
        continue_generation=lambda: events.append("resume"),
    )
    trainer._onload_model = lambda engine, role: events.append("actor-onload")
    trainer._offload_model = lambda engine, role: events.append("actor-offload")
    trainer.eval_rollout = None
    trainer._update_rollout_weights(2)
    assert events == ([] if already_asleep else ["quiesce", "sleep"]) + [
        "actor-onload",
        "update",
        "actor-offload",
        ("wake", ["kv_cache"]),
        "publish",
        "clients",
        "resume",
    ]
    assert not trainer._pd_colocated_asleep


def test_pd_offload_consumers_before_producers(pd_config):
    """D must disconnect remote memory before P unmaps its registered KV."""
    controller = RolloutController(Mock(), pd_config.rollout, Mock())
    controller.prefill_workers = [Mock()]
    events = []
    controller._collective_rpc = lambda method: events.append(("decode", method))

    async def prefill_rpc(method):
        events.append(("prefill", method))

    controller._prefill_rpc = prefill_rpc
    controller.offload()
    assert events == [("decode", "offload"), ("prefill", "offload")]
