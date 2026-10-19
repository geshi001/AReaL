# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
import json
import logging
import math
import os
import time
from argparse import ArgumentParser
from http import HTTPStatus
from typing import Any

import uvloop
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, ORJSONResponse
from vllm.entrypoints.launchers.api_server.entry import run_server
from vllm.entrypoints.launchers.cli_args import (
    make_arg_parser,
    validate_parsed_serve_args,
)
from vllm.entrypoints.openai.completion.api_router import (
    create_completion as _decorated_create_completion,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.scale_out.token_in_token_out.api_router import (
    generate as _decorated_generate,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    GenerateResponse,
)
from vllm.entrypoints.scale_out.token_in_token_out.serving import ServingTokens
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, OpenAIBaseModel
from vllm.entrypoints.serve.utils.api_utils import (
    cli_env_setup,
    load_aware_call,
    validate_json_request,
    with_cancellation,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.utils.argparse_utils import FlexibleArgumentParser

# AReaL's own router for custom endpoints (replaces vLLM's removed global router)
router = APIRouter()

# vLLM already decorates its handlers with @with_cancellation and
# @load_aware_call. AReaL's wrappers below re-apply both, so they must delegate
# to the *undecorated* handler. Applying with_cancellation twice starts two
# listen_for_disconnect tasks on one ASGI receive channel -- its own docstring
# calls that unsafe, since each consumes and discards messages the other needs,
# so a disconnect can be seen by the outer listener while the inner generation
# keeps running and the load counter stays elevated.
original_create_completion = inspect.unwrap(_decorated_create_completion)
original_generate = inspect.unwrap(_decorated_generate)


logger = init_logger("areal_vllm_server")
logger.setLevel(logging.INFO)

# Global event to control generation resume/pause
_generation_run_event = asyncio.Event()
_generation_run_event.set()  # Initially not paused
_pd_policy_version = 0
_pd_active_requests = 0
_pd_native_request_ids: dict[str, str] = {}


async def _interrupt_pd_requests(llm, request_ids: list[str] | None = None) -> None:
    # Frontend abort can discard a completed P export before its output arrives.
    # Keep output processing alive until the engine sends its actual final output.
    # Keep the scheduler running for asynchronous Mooncake receive/DONE cleanup.
    external_ids = [
        native_id
        for native_id, submitted_id in _pd_native_request_ids.items()
        if request_ids is None or submitted_id in request_ids
    ]
    internal_ids = [
        internal_id
        for external_id in external_ids
        for internal_id in llm.output_processor.external_req_ids.get(external_id, ())
    ]
    if internal_ids:
        await llm.engine_core.call_utility_async(
            "abort_requests_with_outputs", internal_ids
        )


async def _reset_pd_prefix_cache(llm) -> bool:
    # vLLM's DPLB call_utility_async broadcasts but returns only engine 0's
    # answer. A safe weight update needs a positive acknowledgement from ALL
    # internal DP engines, including ones with outstanding producer exports.
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    core = llm.engine_core
    if isinstance(core, DPLBAsyncMPClient):
        results = await asyncio.gather(
            *[
                core._call_utility_async(
                    "reset_prefix_cache", False, False, engine=engine
                )
                for engine in core.core_engines
            ]
        )
        return all(result is True for result in results)
    return await llm.reset_prefix_cache() is True


@router.post("/areal_pd/freeze")
async def areal_pd_freeze():
    _generation_run_event.clear()
    return {"admission_frozen": True}


@router.post("/areal_pd/version")
async def areal_pd_version(raw_request: Request):
    global _pd_policy_version
    if _generation_run_event.is_set():
        raise HTTPException(409, "Pause PD generation before changing policy version")
    payload = await raw_request.json()
    _pd_policy_version = int(payload["version"])
    return {"version": _pd_policy_version}


@router.post("/areal_pd/interrupt")
async def areal_pd_interrupt(raw_request: Request):
    payload = await raw_request.json()
    await _interrupt_pd_requests(
        raw_request.app.state.engine_client, payload.get("request_ids")
    )
    return {"interrupted": True}


@router.post("/areal_pd/quiesce")
async def areal_pd_quiesce(raw_request: Request):
    """Freeze admission, then drain producer exports through normal KV cleanup.

    Already exported KV may still be read by a D transfer thread after D aborts.
    Do not free it ourselves: wait for Mooncake's DONE/timeout and require every
    engine's prefix-cache reset to succeed before admitting a weight update.
    """
    _generation_run_event.clear()
    payload = await raw_request.json()
    timeout = float(payload["timeout"])
    llm = raw_request.app.state.engine_client
    try:
        async with asyncio.timeout(timeout):
            await llm.collective_rpc("areal_release_unused_memory")
            while _pd_active_requests:
                # A request can be registered after the first abort snapshot.
                await _interrupt_pd_requests(llm)
                await asyncio.sleep(0.1)
            while not await _reset_pd_prefix_cache(llm):
                await asyncio.sleep(0.5)
            await llm.pause_generation(
                wait_for_inflight_requests=False, clear_cache=True
            )
            await llm.reset_mm_cache()
            await llm.collective_rpc("areal_restore_memory_budget")
    except TimeoutError as exc:
        # Remain closed; caller must not update or resume a mixed-version fleet.
        raise HTTPException(
            503, "PD producer KV did not drain; weight update refused"
        ) from exc
    return {"quiescent": True}


# vLLM 0.18 keeps these timestamps on RequestOutput.metrics but does not expose
# them in its OpenAI CompletionResponse. Newer releases can expose a `metrics`
# object directly. Keep the compatibility shim here, in AReaL's server wrapper,
# instead of patching the installed vLLM package.
_request_timing_metrics: dict[str, dict[str, float | int]] = {}
_original_request_output_to_completion_response = (
    OpenAIServingCompletion.request_output_to_completion_response
)
_original_serve_tokens_full_generator = ServingTokens.serve_tokens_full_generator


def _per_request_metrics_enabled() -> bool:
    return os.getenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", "1") == "1"


def _configure_observability_defaults(parser: ArgumentParser) -> None:
    """Enable detailed collection in the wrapper, without changing YAML config.

    Explicit vLLM CLI options still take precedence. Older vLLM versions can
    use the request-timing shim even when they do not expose the native flag.
    """
    defaults = {
        "enable_logging_iteration_details": True,
        "enable_per_request_metrics": _per_request_metrics_enabled(),
    }
    for name, enabled in defaults.items():
        option = f"--{name.replace('_', '-')}"
        if option in parser._option_string_actions:
            parser.set_defaults(**{name: enabled})
        elif name == "enable_logging_iteration_details":
            logger.warning(
                "Installed vLLM does not support %s; iteration details are unavailable",
                option,
            )


def _duration_ms(end: Any, start: Any) -> float | None:
    if not isinstance(end, int | float) or not isinstance(start, int | float):
        return None
    if not math.isfinite(end) or not math.isfinite(start):
        return None
    if end <= 0 or start <= 0 or end < start:
        return None
    return (float(end) - float(start)) * 1000


def _extract_request_timing_metrics(
    final_res_batch: list[Any],
) -> dict[str, float | int]:
    # Timestamps describe one generation stream, not a batch of prompts or
    # multiple sampled completions. Do not attach the first stream to all of them.
    if len(final_res_batch) != 1:
        return {}
    final_output = final_res_batch[0]
    outputs = getattr(final_output, "outputs", None)
    if outputs is not None and len(outputs) != 1:
        return {}
    metrics = getattr(final_output, "metrics", None)
    if metrics is None:
        return {}

    queue_ms = _duration_ms(
        getattr(metrics, "scheduled_ts", None),
        getattr(metrics, "queued_ts", None),
    )
    prefill_ms = _duration_ms(
        getattr(metrics, "first_token_ts", None),
        getattr(metrics, "scheduled_ts", None),
    )
    decode_ms = _duration_ms(
        getattr(metrics, "last_token_ts", None),
        getattr(metrics, "first_token_ts", None),
    )
    ttft = getattr(metrics, "first_token_latency", None)
    arrival_ttft_ms = (
        float(ttft) * 1000
        if isinstance(ttft, int | float) and math.isfinite(ttft) and ttft > 0
        else None
    )

    num_tokens = getattr(metrics, "num_generation_tokens", None)
    if outputs is not None:
        num_tokens = len(outputs[0].token_ids)
    mean_itl_ms = None
    decode_tokens_per_second = None
    tokens_per_second = None
    if isinstance(num_tokens, int) and num_tokens > 1 and decode_ms is not None:
        output_intervals = num_tokens - 1
        mean_itl_ms = decode_ms / output_intervals
        generation_seconds = decode_ms / 1000
        if generation_seconds > 0:
            decode_tokens_per_second = output_intervals / generation_seconds
    inference_ms = _duration_ms(
        getattr(metrics, "last_token_ts", None),
        getattr(metrics, "scheduled_ts", None),
    )
    if isinstance(num_tokens, int) and inference_ms is not None and inference_ms > 0:
        tokens_per_second = num_tokens * 1000 / inference_ms

    values = {
        "queue_time_ms": queue_ms,
        # Match vLLM 0.26's native definitions. Keep AReaL's arrival-based
        # latency separately so its existing engine TTFT remains comparable.
        "time_to_first_token_ms": prefill_ms,
        "arrival_to_first_token_ms": arrival_ttft_ms,
        "prefill_time_ms": prefill_ms,
        "generation_time_ms": decode_ms,
        "decode_time_ms": decode_ms,
        "mean_itl_ms": mean_itl_ms,
        "tokens_per_second": tokens_per_second,
        "decode_tokens_per_second": decode_tokens_per_second,
    }
    result: dict[str, float | int] = {
        key: value for key, value in values.items() if value is not None
    }

    # Retain the source timestamps for offline cross-reference. Engine-core
    # monotonic timestamps are deliberately not labeled as Unix wall time.
    for field in ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts"):
        value = getattr(metrics, field, None)
        if isinstance(value, int | float) and math.isfinite(value) and value > 0:
            result[f"engine_{field}_monotonic_s"] = float(value)

    # RequestOutput reports how many prompt tokens were skipped by prefix-cache
    # reuse. Keep this per-request value beside the latency metrics so offline
    # analysis can distinguish total prompt length from actual prefill work.
    cached_prompt_tokens = getattr(final_output, "num_cached_tokens", None)
    if (
        isinstance(cached_prompt_tokens, int)
        and not isinstance(cached_prompt_tokens, bool)
        and cached_prompt_tokens >= 0
    ):
        result["cached_prompt_tokens"] = cached_prompt_tokens

    return result


def _record_request_timing(request_id: str, final_res_batch: list[Any]) -> None:
    if not _per_request_metrics_enabled():
        return
    timing = _extract_request_timing_metrics(final_res_batch)
    if timing:
        _request_timing_metrics[request_id] = timing


def _capture_request_output_timing(
    self,
    final_res_batch,
    request,
    request_id,
    created_time,
    model_name,
    tokenizer,
    request_metadata,
):
    response = _original_request_output_to_completion_response(
        self,
        final_res_batch,
        request,
        request_id,
        created_time,
        model_name,
        tokenizer,
        request_metadata,
    )
    if (getattr(request, "n", None) or 1) == 1:
        _record_request_timing(request_id, final_res_batch)
    return response


OpenAIServingCompletion.request_output_to_completion_response = (
    _capture_request_output_timing
)


async def _capture_token_request_output_timing(
    self,
    request,
    result_generator,
    request_id,
    model_name,
    request_metadata,
):
    """Capture final RequestOutput metrics for token-in/token-out responses."""
    final_res_batch: list[Any] = []

    async def capture_final_output():
        async for result in result_generator:
            final_res_batch[:] = [result]
            yield result

    is_pd = "kv_transfer_params" in (request.sampling_params.extra_args or {})
    if is_pd:
        _pd_native_request_ids[request_id] = request.request_id
    try:
        response = await _original_serve_tokens_full_generator(
            self,
            request,
            capture_final_output(),
            request_id,
            model_name,
            request_metadata,
        )
        _record_request_timing(request_id, final_res_batch)
        return response
    finally:
        if is_pd:
            _pd_native_request_ids.pop(request_id, None)


ServingTokens.serve_tokens_full_generator = _capture_token_request_output_timing


class UpdateWeightsRequest(OpenAIBaseModel):
    # The model path with the new weights
    model_path: str
    # The format to load the weights
    load_format: str | None = "auto"
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False


class UpdateWeightsRequestLora(OpenAIBaseModel):
    # The model path with the new weights of lora adaptor
    lora_model_path: str
    # The name of lora adaptor
    lora_name: str
    # The id of the lora adaptor in vllm
    lora_int_id: int
    # The name of the base model for lora adaptors
    base_model_name: str
    # The format to load the weights
    load_format: str | None = "auto"
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False


class UpdateGroupRequest(OpenAIBaseModel):
    master_address: str
    master_port: str
    rank_offset: int
    world_size: int
    backend: str
    group_name: str


class UpdateWeightsFromXcclRequest(OpenAIBaseModel):
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    group_name: str


class UpdateWeightsFromXcclRequestLora(OpenAIBaseModel):
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    lora_name: str
    lora_int_id: int
    lora_target_modules: list[str] | str
    lora_rank: int
    lora_alpha: int
    lora_bias: str
    base_model_name: str
    group_name: str


def to_json_response(success, message):
    content = {"success": success, "message": message}
    if success:
        return JSONResponse(content, status_code=200)
    else:
        return JSONResponse(content, status_code=400)


def build_response(ret_list):
    success = True
    message = ""
    for rank, ret_value in enumerate(ret_list):
        if_success, msg = ret_value
        success = success if if_success else False
        if if_success:
            message += f"TP rank: {rank} success\n"
        else:
            message += f"TP rank: {rank} failed. reason: {msg}\n"
    return to_json_response(success, message)


def _infer_runtime_lora_path(serving_models, lora_name: str, lora_int_id: int) -> str:
    existing = serving_models.lora_requests.get(lora_name)
    if existing is not None and getattr(existing, "lora_path", ""):
        return existing.lora_path
    for request in serving_models.lora_requests.values():
        if getattr(request, "lora_int_id", None) == lora_int_id and getattr(
            request, "lora_path", ""
        ):
            return request.lora_path
    # Runtime XCCL updates do not come with a filesystem path. Use a stable
    # synthetic path so vLLM can still construct a LoRARequest for routing.
    return f"xccl://{lora_name}"


def _register_runtime_lora_name(
    app,
    *,
    lora_name: str,
    lora_int_id: int,
    base_model_name: str | None,
) -> None:
    serving_models = getattr(app.state, "openai_serving_models", None)
    if serving_models is None:
        logger.warning(
            "openai_serving_models missing; skip runtime LoRA registration for %s",
            lora_name,
        )
        return

    requests = serving_models.lora_requests
    runtime_lora_path = _infer_runtime_lora_path(serving_models, lora_name, lora_int_id)

    # Keep at most one public name per adapter id so /v1/models and request
    # routing reflect the current versioned adapter name.
    for name, request in list(requests.items()):
        if getattr(request, "lora_int_id", None) == lora_int_id and name != lora_name:
            del requests[name]

    lora_request = LoRARequest(
        lora_name=lora_name,
        lora_int_id=lora_int_id,
        lora_path=runtime_lora_path,
    )
    if base_model_name is not None:
        lora_request.base_model_name = base_model_name
    # Keep previous versioned names routable for requests admitted before the
    # adapter was updated. Versions can be bounded once request draining is tracked.
    requests[lora_request.lora_name] = lora_request
    logger.info(
        "Registered runtime LoRA adapter alias '%s' for adapter id %s",
        lora_name,
        lora_int_id,
    )


@router.post("/areal_update_weights")
async def areal_update_weight(request: UpdateWeightsRequest, raw_request: Request):
    logger.info(f"API server starts areal_update_weight, {request.model_path}")
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()
    try:
        ret_list = await llm.collective_rpc(
            "areal_update_weights",
            args=(request.model_path,),
        )
    finally:
        await llm.resume_generation()
    return build_response(ret_list)


@router.post("/areal_update_weights_lora")
async def areal_update_weight_lora(
    request: UpdateWeightsRequestLora, raw_request: Request
):
    logger.info(
        f"API server starts areal_update_weight_lora, lora_model_path-{request.lora_model_path}, lora_name-{request.lora_name}, lora_int_id-{request.lora_int_id}, base_model_name-{request.base_model_name}"
    )
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()

    try:
        ret_list = await llm.collective_rpc(
            "areal_update_weights_lora",
            args=(
                request.lora_model_path,
                request.lora_name,
                request.lora_int_id,
                request.base_model_name,
            ),
        )
    finally:
        await llm.resume_generation()

    return build_response(ret_list)


@router.post("/areal_update_weights_xccl")
async def areal_update_weight_xccl(raw_request: Request):
    logger.info("API server starts areal_update_weight_xccl")
    llm = raw_request.app.state.engine_client
    # Callers pause before the first bucket and continue after the last one.
    # Pausing per bucket would run DP dummy forwards through partial weights.
    ret_list = await llm.collective_rpc("areal_update_weight_xccl")
    return build_response(ret_list)


@router.post("/areal_update_weights_lora_xccl")
async def areal_update_weight_lora_xccl(
    request: UpdateWeightsFromXcclRequestLora, raw_request: Request
):
    logger.info("API server starts areal_update_weight_lora_xccl")
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()

    try:
        ret_list = await llm.collective_rpc("areal_update_weight_lora_xccl")
        if all(success for success, _ in ret_list):
            _register_runtime_lora_name(
                raw_request.app,
                lora_name=request.lora_name,
                lora_int_id=request.lora_int_id,
                base_model_name=request.base_model_name,
            )
    finally:
        await llm.resume_generation()

    return build_response(ret_list)


@router.post("/areal_init_weights_update_group")
async def areal_init_weights_update_group(
    request: UpdateGroupRequest, raw_request: Request
):
    logger.info("API server starts areal_init_weights_update_group")
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_init_update_weight_group",
        args=(
            request.master_address,
            request.master_port,
            request.rank_offset,
            request.world_size,
            request.backend,
            request.group_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_set_update_weight_meta")
async def areal_set_weight_meta_xccl(
    request: UpdateWeightsFromXcclRequest, raw_request: Request
):
    logger.info("API server starts areal_set_update_weight_meta_xccl")
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_set_weight_meta",
        args=(
            request.names,
            request.dtypes,
            request.shapes,
            request.group_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_set_update_weight_meta_lora")
async def areal_set_weight_meta_xccl_lora(
    request: UpdateWeightsFromXcclRequestLora, raw_request: Request
):
    logger.info(
        f"API server starts areal_set_update_weight_meta_lora for {request.lora_name} with id {request.lora_int_id}"
    )
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_set_weight_meta_lora",
        args=(
            request.names,
            request.dtypes,
            request.shapes,
            request.group_name,
            request.lora_name,
            request.lora_int_id,
            request.lora_target_modules,
            request.lora_rank,
            request.lora_alpha,
            request.lora_bias,
            request.base_model_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_pause_generation")
async def areal_pause_generation(raw_request: Request):
    logger.info("API server starts areal_pause_generation and aborts all requests")
    llm = raw_request.app.state.engine_client
    # Abort all running and waiting requests
    _generation_run_event.clear()
    await llm.pause_generation(
        wait_for_inflight_requests=False,
        clear_cache=True,
    )
    await llm.reset_mm_cache()
    if llm.vllm_config.kv_transfer_config is not None:
        await llm.collective_rpc("areal_restore_memory_budget")

    return to_json_response(True, "Generation paused and all requests aborted")


@router.post("/areal_continue_generation")
async def areal_continue_generation(raw_request: Request):
    logger.info("API server starts areal_continue_generation")
    llm = raw_request.app.state.engine_client
    await llm.collective_rpc("areal_finish_weight_update")
    if (
        not _generation_run_event.is_set()
        and llm.vllm_config.kv_transfer_config is not None
    ):
        await llm.collective_rpc("areal_prepare_generation")
    await llm.resume_generation()
    _generation_run_event.set()
    return to_json_response(True, "Generation continued")


async def _wait_if_paused():
    """Wait if generation is paused."""
    if not _generation_run_event.is_set():
        await _generation_run_event.wait()


def _attach_request_timing(response: Any) -> Any:
    """Export timing in both the response and the existing instance log."""
    structured = isinstance(response, GenerateResponse)
    if not _per_request_metrics_enabled():
        return ORJSONResponse(response.model_dump()) if structured else response
    if not structured and not isinstance(response, JSONResponse):
        return response

    content = response.model_dump() if structured else json.loads(response.body)
    request_id = content.get("id") or content.get("request_id")
    timing = _request_timing_metrics.pop(request_id, {})
    native_metrics = content.get("metrics")
    # Native vLLM definitions win (notably tokens_per_second); the shim only
    # fills absent fields and supplies token-in/token-out timing on releases
    # where --enable-per-request-metrics covers only the OpenAI endpoints.
    timing = {**timing, **(native_metrics if isinstance(native_metrics, dict) else {})}
    if not timing:
        return ORJSONResponse(content) if structured else response

    content["metrics"] = timing
    # Save one machine-readable record per completed HTTP generation segment,
    # even for workflows that do not export request_timings in rollout JSONL.
    # No prompts, generated text, or token-id arrays are logged here.
    logger.info(
        "AReaL request metrics: %s",
        json.dumps(
            {
                "schema_version": 1,
                "request_id": request_id,
                "recorded_at_unix_ns": time.time_ns(),
                "api_server_pid": os.getpid(),
                "model": content.get("model"),
                "usage": content.get("usage"),
                "finish_reasons": [
                    choice.get("finish_reason") for choice in content.get("choices", [])
                ],
                "metrics": timing,
            },
            separators=(",", ":"),
        ),
    )
    if structured:
        return ORJSONResponse(content)
    headers = {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in {"content-length", "content-type"}
    }
    return JSONResponse(
        content=content,
        status_code=response.status_code,
        headers=headers,
    )


@router.post(
    "/v1/completions",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_completion(request: CompletionRequest, raw_request: Request):
    """Wrapped completions endpoint that respects pause state."""

    await _wait_if_paused()

    # Will not use streaming response here.
    response = await original_create_completion(request, raw_request)

    return _attach_request_timing(response)


@router.post(
    "/inference/v1/generate",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def generate(request: GenerateRequest, raw_request: Request):
    """Wrapped token-in/token-out endpoint that respects pause state.

    Rollout generation runs here, so without this gate a request admitted
    during a weight update would be served by a model that is mid-update. The
    policy lives in AReaL rather than in the vLLM patches: same path, same
    schema, same handler underneath, so the patches stay deletable.
    """

    global _pd_active_requests
    await _wait_if_paused()
    version = raw_request.headers.get("X-Areal-Policy-Version")
    if version is not None:
        if int(version) != _pd_policy_version:
            return JSONResponse(
                {
                    "areal_pd_stale": True,
                    "choices": [
                        {
                            "token_ids": [],
                            "logprobs": {"content": []},
                            "finish_reason": "abort",
                        }
                    ],
                }
            )
        if request.stream:
            raise HTTPException(
                400, "PD transport requires non-streaming token generation"
            )
        _pd_active_requests += 1
    try:
        if (
            not request.stream
            and raw_request.app.state.vllm_config.model_config.enable_return_routed_experts
        ):
            response = await raw_request.app.state.serving_tokens.serve_tokens(
                request, raw_request
            )
            if isinstance(response, ErrorResponse):
                return JSONResponse(
                    content=response.model_dump(), status_code=response.error.code
                )
            return _attach_request_timing(response)
        response = await original_generate(request, raw_request)
        return _attach_request_timing(response)
    finally:
        if version is not None:
            _pd_active_requests -= 1


if __name__ == "__main__":
    # NOTE(simon):
    # This section should be in sync with vllm/entrypoints/cli/main.py for CLI
    # entrypoints.
    import vllm.entrypoints.launchers.api_server.entry as _api_server_module

    # Preserve endpoint plugins that have already wrapped the active builder.
    _original_build_app = _api_server_module.build_app

    # Generation routes AReaL replaces with pause-aware wrappers. Every route
    # that reaches the engine must wait on the pause event, or a weight update
    # can land underneath an admitted request.
    _OVERRIDDEN_POST_ROUTES = ("/v1/completions", "/inference/v1/generate")

    def _areal_build_app(*args, **kwargs):
        """Attach AReaL endpoints and replace generation routes with pause gates."""
        app = _original_build_app(*args, **kwargs)
        replaced = [
            route
            for route in app.router.routes
            if hasattr(route, "path")
            and route.path in _OVERRIDDEN_POST_ROUTES
            and hasattr(route, "methods")
            and "POST" in route.methods
        ]
        # A silently missing route would drop the pause gate, so fail loudly
        # instead of serving unpaused traffic.
        missing = set(_OVERRIDDEN_POST_ROUTES) - {r.path for r in replaced}
        if missing:
            raise RuntimeError(
                f"vLLM did not register the generation routes AReaL wraps: "
                f"{sorted(missing)}. Without the wrapper these routes bypass "
                f"AReaL's weight-update pause gate."
            )
        app.router.routes = [r for r in app.router.routes if r not in replaced]
        app.include_router(router)
        return app

    # Patch build_app so run_server uses our version
    _api_server_module.build_app = _areal_build_app

    cli_env_setup()
    parser = FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server."
    )
    parser = make_arg_parser(parser)
    _configure_observability_defaults(parser)
    args = parser.parse_args()
    # The exact-token rollout endpoint is opt-in in vLLM 0.30.
    args.enable_scale_out = True
    if hasattr(args, "enable_per_request_metrics"):
        # Share the parsed setting with spawned API workers and the compatibility
        # shim, including an explicit --no-enable-per-request-metrics override.
        os.environ["AREAL_VLLM_ENABLE_PER_REQUEST_METRICS"] = (
            "1" if args.enable_per_request_metrics else "0"
        )
    validate_parsed_serve_args(args)

    if getattr(args, "headless", False):
        from vllm.entrypoints.cli.serve import run_headless

        if getattr(args, "api_server_count", None) is None:
            args.api_server_count = 0
        run_headless(args)
    else:
        uvloop.run(run_server(args))
