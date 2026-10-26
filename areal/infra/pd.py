# SPDX-License-Identifier: Apache-2.0

"""PD configuration resolution and token-in/token-out transport.

Workflow placement stays in RolloutController. This module maps each session's
global round-robin index to physical P/D endpoints and executes the two legs.

Each physical segment exports ``pd_prefill_metrics`` and ``pd_prefill_usage``
as returned by P, separate from D's existing top-level metrics. Submitted P/D
request IDs and actual response IDs are recorded separately: vLLM may rewrite
IDs. ``pd_kv_remote_request_id`` is the connector's P-side request identity used
in KV transfer logs; optional remote-engine/transfer IDs are retained when
provided. No block lists or transfer durations are inferred from HTTP timings.
"""

from __future__ import annotations

import asyncio
import copy
import json
import socket
import time
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import orjson

from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import AwexConfig, InferenceEngineConfig, vLLMConfig
from areal.api.io_struct import WeightUpdateMeta
from areal.engine.r3.preprocess import merge_pd_routed_experts
from areal.infra.utils.http import arequest_with_retry
from areal.utils.environ import is_single_controller
from areal.utils.network import find_free_ports

PoolRole = Literal["prefill", "decode"]
SESSION_KEY = "areal_pd_session_id"
SESSION_INDEX_KEY = "areal_pd_session_index"
VERSION_HEADER = "X-Areal-Policy-Version"


def rollout_backend(config: InferenceEngineConfig) -> str:
    return config.pd.decode.backend if config.pd is not None else config.backend


def pool_engine_config(
    config: InferenceEngineConfig, role: PoolRole
) -> InferenceEngineConfig:
    return replace(config, backend=getattr(config.pd, role).backend, pd=None)


def _merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def pool_vllm_config(config, role: PoolRole) -> vLLMConfig:
    values = asdict(config.vllm)
    # vLLMConfig serializes these fields in __post_init__; undo that before
    # merging, then construct exactly once so nested overrides remain usable.
    for name in (
        "compilation_config",
        "additional_config",
        "speculative_config",
        "kv_transfer_config",
    ):
        if isinstance(values[name], str):
            values[name] = json.loads(values[name])
    return vLLMConfig(**_merge(values, getattr(config.rollout.pd, role).vllm))


def pool_awex_config(config, role: PoolRole) -> AwexConfig:
    return AwexConfig(
        **_merge(asdict(config.awex), getattr(config.rollout.pd, role).awex)
    )


def pd_weight_update_metas(config) -> list[WeightUpdateMeta]:
    if config.rollout.scheduling_strategy.type == "colocation":
        values = asdict(config.awex)
        device_backend = values.pop("device_backend")
        values["use_mindspeed"] = values["use_mindspeed"] or device_backend == "npu"
        meta = WeightUpdateMeta.from_awex(**values)
        meta.reader_world_sizes = []
        for role in ("prefill", "decode"):
            alloc = ModelAllocation.from_str(getattr(config.rollout.pd, role).backend)
            meta.reader_world_sizes.extend(
                [alloc.parallel.tp_size * alloc.parallel.pp_size]
                * alloc.parallel.dp_size
            )
        return [meta]
    metas = []
    for role in ("prefill", "decode"):
        values = asdict(pool_awex_config(config, role))
        device_backend = values.pop("device_backend")
        values["use_mindspeed"] = values["use_mindspeed"] or device_backend == "npu"
        if values["weights_exchange_ipc_backend"] == "cuda":
            values["weights_exchange_ipc_backend"] = "cpu"
        meta = WeightUpdateMeta.from_awex(**values)
        meta.pd_pool = role
        metas.append(meta)
    return metas


def validate_pd(config, *, training: bool) -> None:
    """Reject unsupported combinations before allocating any workers."""
    rollout = config.rollout
    if rollout.pd is None:
        return
    if not is_single_controller() or rollout._version != "v1":
        raise ValueError("PD requires v1 single-controller mode")
    if rollout.backend:
        raise ValueError("With rollout.pd, specify backend in each pool only")
    if rollout.pd.connector != "MooncakeConnectorV1":
        raise ValueError("PD currently supports Ascend MooncakeConnectorV1 only")
    if rollout.use_lora:
        raise ValueError("PD does not yet support LoRA")
    tensor_sizes = {}
    cache_layouts = []
    for role in ("prefill", "decode"):
        alloc = ModelAllocation.from_str(getattr(rollout.pd, role).backend)
        runtime = pool_vllm_config(config, role)
        parallel = alloc.parallel
        args = vLLMConfig.build_args(runtime, parallel.tp_size, parallel.pp_size)
        tp = args["tensor_parallel_size"]
        pp = args["pipeline_parallel_size"]
        tensor_sizes[role] = tp
        if (
            alloc.backend != "vllm"
            or parallel.cp_size != 1
            or runtime.data_parallel_size * tp * pp
            != parallel.tp_size * parallel.pp_size
        ):
            raise ValueError(f"PD {role}: allocation must match vLLM DP * TP * PP")
        if pp != 1:
            raise ValueError("PD currently requires PP=1 in both pools")
        if runtime.kv_transfer_config:
            raise ValueError("PD owns kv_transfer_config")
        cache_layouts.append((runtime.model, runtime.dtype))
    if cache_layouts[0] != cache_layouts[1]:
        raise ValueError("PD pools must share model and dtype")
    if tensor_sizes["prefill"] % tensor_sizes["decode"] != 0:
        raise ValueError("PD requires prefill TP to be a multiple of decode TP")
    if training:
        if config.awex is None:
            raise ValueError("PD training requires a shared awex configuration")
        actor = config.actor
        if (
            actor._version != "v1"
            or actor.weight_update_mode != "awex"
            or ModelAllocation.from_str(actor.backend).backend != "megatron"
            or actor.use_lora
        ):
            raise ValueError("PD training currently requires v1 Megatron + Awex")
        if actor.scheduling_strategy.type == "colocation":
            raise ValueError(
                "PD colocation must place rollout on actor, not actor on rollout"
            )
        if rollout.scheduling_strategy.type == "colocation":
            if rollout.pd.prefill.awex or rollout.pd.decode.awex:
                raise ValueError("PD colocation uses one shared awex configuration")
            strategy = rollout.scheduling_strategy
            if (
                config.scheduler.type != "ray"
                or strategy.target != "actor"
                or not strategy.fork
            ):
                raise ValueError("PD colocation requires Ray grouped forks on actor")
            if not config.enable_offload or not all(
                pool_vllm_config(config, role).enable_sleep_mode
                for role in ("prefill", "decode")
            ):
                raise ValueError(
                    "PD colocation requires actor offload and vLLM sleep mode"
                )
            inference_size = sum(
                ModelAllocation.from_str(getattr(rollout.pd, role).backend).world_size
                for role in ("prefill", "decode")
            )
            if inference_size != ModelAllocation.from_str(actor.backend).world_size:
                raise ValueError(
                    "PD colocated P/D pools must cover the actor devices exactly"
                )
        else:
            for engine in (actor, rollout):
                for spec in engine.scheduling_spec:
                    if spec.env_vars.get("AWEX_DESTROY_PG_AFTER_UPDATE") != "1":
                        raise ValueError(
                            "PD requires AWEX_DESTROY_PG_AFTER_UPDATE=1 "
                            "on actor and rollout workers"
                        )
        for role in ("prefill", "decode"):
            awex = pool_awex_config(config, role)
            colocated = rollout.scheduling_strategy.type == "colocation"
            if awex.comm_backend != "hccl" or awex.enable_colocate_mode != colocated:
                raise ValueError(
                    "PD Awex requires HCCL; IPC colocation must match device placement"
                )


def build_pd_server_args(config) -> dict[str, dict[str, Any]]:
    runtimes = {role: pool_vllm_config(config, role) for role in ("prefill", "decode")}
    result = {}
    for role, runtime in runtimes.items():
        alloc = ModelAllocation.from_str(getattr(config.rollout.pd, role).backend)
        result[role] = vLLMConfig.build_args(
            runtime,
            tp_size=alloc.parallel.tp_size,
            pp_size=alloc.parallel.pp_size,
        )
    topology = {
        role: {
            "dp_size": args["data_parallel_size"],
            "tp_size": args["tensor_parallel_size"],
        }
        for role, args in result.items()
    }
    for role, args in result.items():
        args["kv_transfer_config"] = {
            "kv_connector": config.rollout.pd.connector,
            "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
            "kv_buffer_device": "npu",
            "kv_connector_extra_config": topology,
        }
        if config.rollout.initial_weight_source == "actor":
            args["load_format"] = "dummy"
    return result


def reserve_kv_ports(server_args: dict[str, Any]) -> list[socket.socket]:
    """Allocate the connector's contiguous internal-DP handshake port range.

    Called before multi-node arguments are cloned so every node of an instance
    uses the same base port. Input is the unresolved dict from build_pd_server_args.
    """
    transfer = dict(server_args["kv_transfer_config"])
    span = (
        server_args["data_parallel_size"]
        * server_args["tensor_parallel_size"]
        * server_args["pipeline_parallel_size"]
    )
    for _ in range(100):
        base = find_free_ports(1, port_range=(10000, 32768 - span))[0]
        reserved = []
        try:
            for port in range(base, base + span):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                reserved.append(sock)
                sock.bind(("0.0.0.0", port))
        except OSError:
            for sock in reserved:
                sock.close()
            continue
        transfer["kv_port"] = base
        server_args["kv_transfer_config"] = json.dumps(transfer)
        return reserved
    raise RuntimeError("Cannot allocate a contiguous PD KV handshake port range")


@dataclass(frozen=True)
class PDEndpoint:
    address: str
    dp_size: int


@dataclass(frozen=True)
class PDGenerationPlan:
    prefill: PDEndpoint
    prefill_dp_rank: int
    decode: PDEndpoint
    decode_dp_rank: int


class PDTransport:
    def __init__(self, prefill: list[PDEndpoint], decode: list[PDEndpoint]):
        self.prefill = prefill
        self.decode = decode

    def plan(self, session_index: int) -> PDGenerationPlan:
        prefill = self.prefill[session_index % len(self.prefill)]
        decode = self.decode[session_index % len(self.decode)]
        return PDGenerationPlan(
            prefill,
            (session_index // len(self.prefill)) % prefill.dp_size,
            decode,
            (session_index // len(self.decode)) % decode.dp_size,
        )

    async def generate(
        self,
        *,
        session,
        payload: dict,
        session_index: int,
        version: int,
        timeout: float,
        return_routed_experts: bool = False,
    ) -> dict:
        plan = self.plan(session_index)
        # Each partial segment is a fresh KV transfer, never reuse stale metadata.
        request_id = uuid.uuid4().hex
        # Token arrays are read-only; isolate only the parameters changed per leg.
        prefill = {**payload, "sampling_params": dict(payload["sampling_params"])}
        prefill["request_id"] = f"pd-p-{request_id}"
        params = prefill["sampling_params"]
        params.update(max_tokens=1, min_tokens=1)
        if return_routed_experts:
            params["routed_experts_prompt_start"] = 0
            params["detokenize"] = False
            params.pop("stop", None)
        params["extra_args"] = {
            "kv_transfer_params": {
                "do_remote_decode": True,
                "do_remote_prefill": False,
            }
        }
        cancelled = False

        def finish(result: dict) -> dict:
            if cancelled:
                raise asyncio.CancelledError
            return result

        async def send(endpoint: PDEndpoint, body: dict, dp_rank: int) -> dict:
            nonlocal cancelled
            task = asyncio.create_task(
                arequest_with_retry(
                    session=session,
                    addr=endpoint.address,
                    endpoint="/inference/v1/generate",
                    payload=body,
                    headers={
                        "X-data-parallel-rank": str(dp_rank),
                        VERSION_HEADER: str(version),
                    },
                    max_retries=1,
                    timeout=timeout,
                    **({"json_loads": orjson.loads} if return_routed_experts else {}),
                )
            )
            while not task.done():
                try:
                    if not cancelled:
                        return await asyncio.shield(task)
                    await arequest_with_retry(
                        session=session,
                        addr=endpoint.address,
                        endpoint="/areal_pd/interrupt",
                        payload={"request_ids": [body["request_id"]]},
                        max_retries=1,
                        timeout=timeout,
                    )
                    await asyncio.wait([task], timeout=0.1)
                except asyncio.CancelledError:
                    if task.cancelled():
                        raise
                    cancelled = True
            return task.result()

        async with asyncio.timeout(timeout):
            started = time.perf_counter()
            response = await send(plan.prefill, prefill, plan.prefill_dp_rank)
            prefill_finished = time.perf_counter()
            pd_metrics = {
                "pd_session_index": session_index,
                "pd_segment_id": request_id,
                "pd_prefill_request_id": prefill["request_id"],
                "pd_prefill_http_ms": (prefill_finished - started) * 1000,
                "pd_prefill_addr": plan.prefill.address,
                "pd_decode_addr": plan.decode.address,
                "pd_prefill_dp_rank": plan.prefill_dp_rank,
                "pd_decode_dp_rank": plan.decode_dp_rank,
            }
            # Preserve native P timings/cache counts without labeling them as D
            # metrics or copying P's transport token into the training output.
            for name in ("metrics", "usage"):
                if isinstance(response.get(name), dict):
                    pd_metrics[f"pd_prefill_{name}"] = copy.deepcopy(response[name])
            prefill_response_id = response.get("id") or response.get("request_id")
            if isinstance(prefill_response_id, str) and prefill_response_id:
                pd_metrics["pd_prefill_response_id"] = prefill_response_id
            # A version fence aborts an old segment without submitting stale KV.
            if response.get("areal_pd_stale"):
                response["metrics"] = pd_metrics
                return finish(response)
            transfer = response.get("kv_transfer_params")
            choices = response.get("choices", [])
            if not transfer and choices and choices[0]["finish_reason"] == "abort":
                # P's speculative transport token is never a policy sample.
                return finish(
                    {
                        "choices": [
                            {
                                "token_ids": [],
                                "logprobs": {"content": []},
                                "finish_reason": "abort",
                            }
                        ],
                        "metrics": pd_metrics,
                    }
                )
            if not transfer or not transfer["do_remote_prefill"]:
                raise RuntimeError(
                    "PD prefill did not return Mooncake KV transfer metadata"
                )
            decode = {**payload, "sampling_params": dict(payload["sampling_params"])}
            decode["request_id"] = f"pd-d-{request_id}"
            decode["sampling_params"]["extra_args"] = {"kv_transfer_params": transfer}
            if return_routed_experts:
                decode["sampling_params"]["routed_experts_prompt_start"] = (
                    len(payload["token_ids"]) - 1
                )
            pd_metrics["pd_decode_request_id"] = decode["request_id"]
            for name in ("remote_request_id", "remote_engine_id", "transfer_id"):
                value = transfer.get(name)
                if isinstance(value, str) and value:
                    pd_metrics[f"pd_kv_{name}"] = value
            # P's one generated token is transport metadata, NOT training output.
            result = await send(plan.decode, decode, plan.decode_dp_rank)
            decode_finished = time.perf_counter()
            if return_routed_experts:
                choice = result["choices"][0]
                output_tokens = len(choice.get("token_ids") or [])
                if output_tokens:
                    choice["routed_experts"] = merge_pd_routed_experts(
                        response["choices"][0]["routed_experts"],
                        choice["routed_experts"],
                        prompt_tokens=len(payload["token_ids"]),
                        output_tokens=output_tokens,
                    )
            decode_response_id = result.get("id") or result.get("request_id")
            if isinstance(decode_response_id, str) and decode_response_id:
                pd_metrics["pd_decode_response_id"] = decode_response_id
            result["metrics"] = {
                **(result.get("metrics") or {}),
                **pd_metrics,
                "pd_decode_http_ms": (decode_finished - prefill_finished) * 1000,
            }
            return finish(result)
