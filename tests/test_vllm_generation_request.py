# SPDX-License-Identifier: Apache-2.0

"""Transport contract for the vLLM backend's generation requests.

Text and multimodal prompts both go to ``/inference/v1/generate``, which
consumes the token ids we send verbatim, so the prompt training scores is the
prompt that ran. Media travels beside those ids as ``content_parts`` rather
than as messages, so the server never re-renders the conversation.
"""

import asyncio
import base64
from io import BytesIO
from queue import Queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import numpy as np
import pytest
from PIL import Image

from areal.api.cli_args import GenerationHyperparameters, vLLMConfig
from areal.api.io_struct import ModelRequest
from areal.engine.vllm_remote import VLLMBackend


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_pd_native_request_tracking_is_cleaned_after_response(monkeypatch, fails):
    """Abort uses native external IDs and retains the normal response path."""
    from areal.engine.vllm_ext import areal_vllm_server as server

    ids = {}
    monkeypatch.setattr(server, "_pd_native_request_ids", ids)
    llm = SimpleNamespace(
        abort=AsyncMock(),
        output_processor=SimpleNamespace(
            external_req_ids={"pd-native": ["core-native"]}
        ),
        engine_core=SimpleNamespace(call_utility_async=AsyncMock()),
    )

    derender = object()

    async def serve(*args, derender_request):
        assert derender_request is derender
        assert ids == {"pd-native": "pd-client"}
        await server._interrupt_pd_requests(llm)
        if fails:
            raise RuntimeError("response failed")
        return "partial-output"

    monkeypatch.setattr(server, "_original_serve_tokens_full_generator", serve)
    request = SimpleNamespace(
        request_id="pd-client",
        sampling_params=SimpleNamespace(extra_args={"kv_transfer_params": {}}),
    )
    call = server._capture_token_request_output_timing(
        None, request, None, "pd-native", None, None, derender_request=derender
    )
    if fails:
        with pytest.raises(RuntimeError, match="response failed"):
            await call
    else:
        assert await call == "partial-output"
    llm.engine_core.call_utility_async.assert_awaited_once_with(
        "abort_requests_with_outputs", ["core-native"]
    )
    llm.abort.assert_not_awaited()
    assert not ids


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [None, ["client-a"], ["missing"]])
async def test_pd_interrupt_selects_only_owned_native_requests(monkeypatch, selected):
    """A cancelled segment cannot abort another session sharing its server."""
    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setattr(
        server,
        "_pd_native_request_ids",
        {"native-a": "client-a", "native-b": "client-b"},
    )
    mapping = {"native-a": ["core-a"], "native-b": ["core-b"]}
    llm = SimpleNamespace(
        abort=AsyncMock(),
        output_processor=SimpleNamespace(external_req_ids=mapping),
        engine_core=SimpleNamespace(call_utility_async=AsyncMock()),
    )
    request = SimpleNamespace(
        json=AsyncMock(
            return_value={} if selected is None else {"request_ids": selected}
        ),
        app=SimpleNamespace(state=SimpleNamespace(engine_client=llm)),
    )
    await server.areal_pd_interrupt(request)
    expected = (
        ["core-a", "core-b"]
        if selected is None
        else (["core-a"] if selected == ["client-a"] else [])
    )
    if expected:
        llm.engine_core.call_utility_async.assert_awaited_once_with(
            "abort_requests_with_outputs", expected
        )
    else:
        llm.engine_core.call_utility_async.assert_not_awaited()
    llm.abort.assert_not_awaited()
    assert mapping == {"native-a": ["core-a"], "native-b": ["core-b"]}


@pytest.mark.parametrize("already_finished", [False, True])
def test_core_abort_outputs_do_not_replace_completed_exports(already_finished):
    """Only engine-confirmed aborts emit an abort, never a completed P export."""
    from unittest.mock import Mock

    from vllm.v1.engine import FinishReason
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.request import RequestStatus

    requests = [SimpleNamespace(request_id="core-a", client_index=0)]
    engine = EngineCoreProc.__new__(EngineCoreProc)
    engine.scheduler = SimpleNamespace(
        finish_requests=Mock(return_value=[] if already_finished else requests)
    )
    engine.output_queue = Queue()
    completed_export = object()
    if already_finished:
        engine.output_queue.put((0, completed_export))
    engine.abort_requests_with_outputs(["core-a"])
    engine.scheduler.finish_requests.assert_called_once_with(
        ["core-a"], RequestStatus.FINISHED_ABORTED
    )
    client, output = engine.output_queue.get_nowait()
    assert client == 0
    if already_finished:
        assert output is completed_export
    else:
        assert output.outputs[0].request_id == "core-a"
        assert output.outputs[0].finish_reason == FinishReason.ABORT
        assert output.outputs[0].new_token_ids == []
    assert engine.output_queue.empty()


@pytest.mark.asyncio
async def test_pd_quiesce_aborts_then_waits_for_all_kv_exports(monkeypatch):
    """The producer fence cannot be skipped even after native abort returns."""
    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setattr(server, "_pd_active_requests", 1)
    reset = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(server, "_reset_pd_prefix_cache", reset)

    async def interrupt_request(llm):
        monkeypatch.setattr(server, "_pd_active_requests", 0)

    interrupt = AsyncMock(side_effect=interrupt_request)
    monkeypatch.setattr(server, "_interrupt_pd_requests", interrupt)

    async def reclaim(method):
        assert not server._generation_run_event.is_set()
        if method == "areal_release_unused_memory":
            assert server._pd_active_requests == 1
            interrupt.assert_not_awaited()
            reset.assert_not_awaited()
        else:
            assert method == "areal_restore_memory_budget"
            llm.pause_generation.assert_awaited_once()
            llm.reset_mm_cache.assert_awaited_once()

    async def pause(**kwargs):
        assert reset.await_count == 2

    llm = SimpleNamespace(
        collective_rpc=AsyncMock(side_effect=reclaim),
        pause_generation=AsyncMock(side_effect=pause),
        reset_mm_cache=AsyncMock(),
    )
    request = SimpleNamespace(
        json=AsyncMock(return_value={"timeout": 2}),
        app=SimpleNamespace(state=SimpleNamespace(engine_client=llm)),
    )
    assert await server.areal_pd_quiesce(request) == {"quiescent": True}
    assert llm.collective_rpc.await_args_list == [
        call("areal_release_unused_memory"),
        call("areal_restore_memory_budget"),
    ]
    interrupt.assert_awaited_once_with(llm)
    llm.pause_generation.assert_awaited_once()
    assert not server._generation_run_event.is_set()
    server._generation_run_event.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
async def test_pause_restores_pd_budget_before_weight_refresh(monkeypatch, pd):
    """Generation-only limits must not constrain Awex's temporary tensors."""
    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setattr(server, "_generation_run_event", asyncio.Event())
    server._generation_run_event.set()

    async def restore(method):
        assert method == "areal_restore_memory_budget"
        assert not server._generation_run_event.is_set()
        llm.pause_generation.assert_awaited_once()
        llm.reset_mm_cache.assert_awaited_once()

    llm = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config={} if pd else None),
        collective_rpc=AsyncMock(side_effect=restore),
        pause_generation=AsyncMock(),
        reset_mm_cache=AsyncMock(),
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(engine_client=llm))
    )
    await server.areal_pause_generation(request)
    assert llm.collective_rpc.await_count == int(pd)


def _image_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


IMAGE_PAD = 151655
VIDEO_PAD = 151656


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pd,warmup_fails,already_running",
    [
        (True, False, False),
        (False, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
async def test_resume_prepares_pd_workers_before_admitting_requests(
    monkeypatch, pd, warmup_fails, already_running
):
    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setattr(server, "_generation_run_event", asyncio.Event())
    if already_running:
        server._generation_run_event.set()

    async def prepare(method):
        llm.resume_generation.assert_not_awaited()
        if method == "areal_finish_weight_update":
            return
        assert method == "areal_prepare_generation"
        assert not server._generation_run_event.is_set()
        if warmup_fails:
            raise RuntimeError("warmup failed")

    llm = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config={} if pd else None),
        collective_rpc=AsyncMock(side_effect=prepare),
        resume_generation=AsyncMock(),
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(engine_client=llm))
    )
    if warmup_fails:
        with pytest.raises(RuntimeError, match="warmup failed"):
            await server.areal_continue_generation(request)
        llm.resume_generation.assert_not_awaited()
        assert not server._generation_run_event.is_set()
    else:
        await server.areal_continue_generation(request)
        llm.resume_generation.assert_awaited_once()
        assert server._generation_run_event.is_set()
    expected = [call("areal_finish_weight_update")]
    if pd and not already_running:
        expected.append(call("areal_prepare_generation"))
    assert llm.collective_rpc.await_args_list == expected


def test_vllm_server_args_enable_routed_expert_capture():
    config = vLLMConfig(model="model", enable_return_routed_experts=True)

    args = vLLMConfig.build_args(config, tp_size=2, pp_size=1)

    assert args["enable_return_routed_experts"] is True


class _QwenLikeTokenizer:
    """Resolves the Qwen media placeholders and nothing else."""

    _ids = {"<|image_pad|>": IMAGE_PAD, "<|video_pad|>": VIDEO_PAD}

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token)

    def convert_ids_to_tokens(self, token_id):
        for token, tid in self._ids.items():
            if tid == token_id:
                return token
        return None


def _vision_request(gconfig: GenerationHyperparameters) -> ModelRequest:
    """A one-image request carrying both prompt representations.

    ``input_ids`` is vision-expanded (4 placeholders); ``collapsed_input_ids``
    is the same prompt with the single unexpanded placeholder vLLM expects.
    A tokenizer is mandatory: the placeholder-count guard refuses to run blind.
    """
    return ModelRequest(
        input_ids=[11, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 12],
        collapsed_input_ids=[11, IMAGE_PAD, 12],
        gconfig=gconfig,
        image_data=[_image_b64()],
        tokenizer=_QwenLikeTokenizer(),
    )


# ---------------------------------------------------------------------------
# Request building
# ---------------------------------------------------------------------------


def test_text_request_sends_token_ids_to_the_generate_endpoint():
    """Test that a text prompt is sent as token ids, not re-rendered text."""
    gconfig = GenerationHyperparameters(max_new_tokens=8)
    req = ModelRequest(input_ids=[11, 12, 13], gconfig=gconfig)

    http_req = VLLMBackend().build_generation_request(req, with_lora=False, version=0)

    assert http_req.endpoint == "/inference/v1/generate"
    assert http_req.payload["token_ids"] == [11, 12, 13]
    # The prompt must be carried as ids only; nothing may re-render it.
    assert "prompt" not in http_req.payload
    assert "messages" not in http_req.payload


def test_text_request_nests_sampling_params():
    """Test that sampling options move under the native sampling_params object."""
    gconfig = GenerationHyperparameters(
        max_new_tokens=8, frequency_penalty=0.5, stop=["STOP"], top_p=0.9
    )
    req = ModelRequest(input_ids=[11, 12], gconfig=gconfig)

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    sampling_params = payload["sampling_params"]
    assert sampling_params["frequency_penalty"] == 0.5
    assert sampling_params["stop"] == ["STOP"]
    assert sampling_params["top_p"] == 0.9
    assert sampling_params["max_tokens"] == 8
    # Flat OpenAI-style keys must not leak alongside the nested object.
    assert "frequency_penalty" not in payload


def test_stop_strings_are_forwarded_with_detokenization_left_on():
    """Test that stop strings survive, which requires server-side detokenization.

    vLLM raises when `stop` is set and `detokenize` is False, so the request
    must never disable detokenization as an optimisation.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=4, stop=["STOP"])
    req = ModelRequest(input_ids=[11], gconfig=gconfig)

    sampling_params = (
        VLLMBackend()
        .build_generation_request(req, with_lora=False, version=0)
        .payload["sampling_params"]
    )

    assert sampling_params["stop"] == ["STOP"]
    assert "detokenize" not in sampling_params


def test_greedy_maps_to_zero_temperature():
    """Test that greedy decoding is expressed as temperature 0."""
    gconfig = GenerationHyperparameters(max_new_tokens=4, greedy=True, temperature=0.7)
    req = ModelRequest(input_ids=[11], gconfig=gconfig)

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert payload["sampling_params"]["temperature"] == 0.0


def test_beam_search_is_rejected_rather_than_silently_dropped():
    """Test that an unsupported option fails loudly.

    use_beam_search is not a native SamplingParams field, so forwarding it
    would silently change decoding behaviour.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=4, use_beam_search=True)
    req = ModelRequest(input_ids=[11], gconfig=gconfig)

    with pytest.raises(NotImplementedError, match="beam search"):
        VLLMBackend().build_generation_request(req, with_lora=False, version=0)


def test_lora_names_the_versioned_adapter_on_the_generate_endpoint():
    """Test that LoRA still selects an adapter under the new transport."""
    gconfig = GenerationHyperparameters(max_new_tokens=4, lora_name="adapter")
    req = ModelRequest(input_ids=[11], gconfig=gconfig)

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=True, version=3).payload
    )

    assert "adapter" in payload["model"]


def test_lora_with_an_empty_name_fails():
    """Test that enabling LoRA with a blank adapter name is an error."""
    gconfig = GenerationHyperparameters(max_new_tokens=4, lora_name="")
    req = ModelRequest(input_ids=[11], gconfig=gconfig)

    with pytest.raises(ValueError, match="lora_name"):
        VLLMBackend().build_generation_request(req, with_lora=True, version=0)


def test_vision_request_uses_the_same_endpoint_with_raw_media():
    """Test that images ride along with exact token ids on one endpoint.

    No messages cross the inference boundary, so the server cannot re-render
    the prompt into something other than what training will score.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=8, stop=["STOP"])
    http_req = VLLMBackend().build_generation_request(
        _vision_request(gconfig), with_lora=False, version=0
    )

    assert http_req.endpoint == "/inference/v1/generate"
    assert "messages" not in http_req.payload
    assert http_req.payload["sampling_params"]["stop"] == ["STOP"]
    assert http_req.payload["content_parts"][0]["url"].startswith(
        "data:image/png;base64,"
    )


def test_vision_request_sends_collapsed_ids_and_expects_the_expanded_prompt():
    """Test that the wire carries the collapsed prompt and the expanded one.

    vLLM expands placeholders itself, so sending the expanded prompt would
    expand it twice; expected_token_ids is what the server must reproduce.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=8)
    req = _vision_request(gconfig)

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert payload["token_ids"] == req.collapsed_input_ids
    assert payload["expected_token_ids"] == req.input_ids
    assert payload["token_ids"] != payload["expected_token_ids"]


def test_vision_request_without_a_collapsed_prompt_fails():
    """Test that a multimodal request missing the collapsed form is an error.

    Falling back to input_ids would silently double-expand the placeholders.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=8)
    req = _vision_request(gconfig)
    req.collapsed_input_ids = None

    with pytest.raises(ValueError, match="collapsed_input_ids"):
        VLLMBackend().build_generation_request(req, with_lora=False, version=0)


def test_text_request_sends_no_media_or_expectation():
    """Test that the text path stays on the plain token-in branch."""
    req = ModelRequest(
        input_ids=[11, 12], gconfig=GenerationHyperparameters(max_new_tokens=4)
    )

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert "content_parts" not in payload
    assert "expected_token_ids" not in payload


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def test_parse_reads_token_ids_directly_from_the_generate_response():
    """Test that the native response needs no "token:123" string parsing."""
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "token_ids": [5, 6, 7],
                "logprobs": {
                    "content": [
                        {"token": "a", "logprob": -0.1},
                        {"token": "b", "logprob": -0.2},
                        {"token": "c", "logprob": -0.3},
                    ]
                },
            }
        ]
    }

    result = VLLMBackend().parse_generation_response(response)

    assert result.output_tokens == [5, 6, 7]
    assert result.output_logprobs == [-0.1, -0.2, -0.3]
    assert result.stop_reason == "stop"


def test_parse_decodes_routed_experts_from_npy_payload():
    routes = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    buffer = BytesIO()
    np.save(buffer, routes)
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "token_ids": [5],
                "logprobs": {"content": [{"token": "a", "logprob": -0.1}]},
                "routed_experts": base64.b64encode(buffer.getvalue()).decode(),
            }
        ]
    }

    result = VLLMBackend().parse_generation_response(response)

    np.testing.assert_array_equal(result.routed_experts, routes)


def test_parse_rejects_desynced_tokens_and_logprobs():
    """Test that parallel sequences of unequal length are an error.

    Silently zipping them would misattribute every logprob after the gap.
    """
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "token_ids": [5, 6, 7],
                "logprobs": {"content": [{"token": "a", "logprob": -0.1}]},
            }
        ]
    }

    with pytest.raises(ValueError, match="parallel"):
        VLLMBackend().parse_generation_response(response)


def test_extend_prompt_advances_both_forms_together():
    """Test that resuming an interrupted generation keeps the forms aligned.

    Advancing only one would make the server's expansion disagree with
    expected_token_ids, failing every retry after a weight update.
    """
    req = ModelRequest(
        input_ids=[1, 2, 3],
        collapsed_input_ids=[1, 9, 3],
        gconfig=GenerationHyperparameters(max_new_tokens=4),
    )

    req.extend_prompt([77, 78])

    assert req.input_ids == [1, 2, 3, 77, 78]
    assert req.collapsed_input_ids == [1, 9, 3, 77, 78]


def test_extend_prompt_on_a_text_request_leaves_no_collapsed_form():
    """Test that text-only requests keep a single representation."""
    req = ModelRequest(
        input_ids=[1, 2], gconfig=GenerationHyperparameters(max_new_tokens=4)
    )

    req.extend_prompt([5])

    assert req.input_ids == [1, 2, 5]
    assert req.collapsed_input_ids is None


def test_copy_preserves_the_collapsed_form_independently():
    """Test that copies do not share the collapsed prompt list."""
    req = ModelRequest(
        input_ids=[1, 2],
        collapsed_input_ids=[1, 9],
        gconfig=GenerationHyperparameters(max_new_tokens=4),
    )

    clone = req.copy()
    clone.extend_prompt([3])

    assert req.collapsed_input_ids == [1, 9]
    assert clone.collapsed_input_ids == [1, 9, 3]


def test_parse_handles_an_abort_with_no_output():
    """Test that an aborted request yields an empty result, not a crash.

    Aborts happen on every weight update, so this path is load bearing.
    """
    response = {
        "choices": [{"finish_reason": "abort", "token_ids": [], "logprobs": None}]
    }

    result = VLLMBackend().parse_generation_response(response)

    assert result.output_tokens == []
    assert result.output_logprobs == []
    assert result.stop_reason == "abort"


def test_media_placeholders_are_prohibited_at_the_sampler():
    """Test that reserved media tokens are banned, not merely filtered later.

    Filtering the response is too late for an interrupted generation: the abort
    loop appends each partial segment to both prompts before the client-side
    filter runs, so a sampled placeholder would reach the next request and fail
    media matching or the exact-token check.
    """
    gconfig = GenerationHyperparameters(max_new_tokens=8)
    payload = (
        VLLMBackend()
        .build_generation_request(_vision_request(gconfig), with_lora=False, version=0)
        .payload
    )

    assert payload["sampling_params"]["bad_words"] == ["<|image_pad|>", "<|video_pad|>"]


def test_sampler_ban_follows_the_placeholder_the_processor_declares():
    """Test that the ban targets the model's own placeholder, not a fixed name.

    vLLM expands whatever ``hf_processor.image_token`` names, so a ban built
    from the same attribute cannot aim at the wrong token on a non-Qwen VLM.
    """

    class _Processor:
        image_token = "<pic>"
        video_token = "<vid>"

    class _Tokenizer:
        _ids = {"<pic>": 7, "<vid>": 8}

        def convert_tokens_to_ids(self, token):
            return self._ids.get(token)

        def convert_ids_to_tokens(self, token_id):
            for token, tid in self._ids.items():
                if tid == token_id:
                    return token
            return None

    req = _vision_request(GenerationHyperparameters(max_new_tokens=8))
    req.processor = _Processor()
    req.tokenizer = _Tokenizer()
    # This model's placeholder is <pic> (id 7), so its prompts carry that id --
    # the count guard reads the same declaration as the ban.
    req.input_ids = [11, 7, 7, 7, 7, 12]
    req.collapsed_input_ids = [11, 7, 12]

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert payload["sampling_params"]["bad_words"] == ["<pic>", "<vid>"]


def test_media_request_rejected_when_no_placeholder_resolves():
    """Test that an unresolvable placeholder is refused, not silently accepted.

    Such a prompt cannot be checked against its media, and vLLM could not expand
    it either, so failing here beats an opaque render error on the server.
    """

    class _ForeignTokenizer:
        def convert_tokens_to_ids(self, token):
            return None

        def convert_ids_to_tokens(self, token_id):
            return None

    req = _vision_request(GenerationHyperparameters(max_new_tokens=8))
    req.tokenizer = _ForeignTokenizer()

    with pytest.raises(ValueError, match="collapsed media marker"):
        VLLMBackend().build_generation_request(req, with_lora=False, version=0)


def test_media_request_rejected_without_a_tokenizer():
    """Test that the placeholder guard refuses to run blind.

    Skipping validation when no tokenizer is reachable would let a prompt whose
    placeholder count disagrees with its media reach the server unchecked.
    """
    req = _vision_request(GenerationHyperparameters(max_new_tokens=8))
    req.tokenizer = None

    with pytest.raises(ValueError, match="needs a tokenizer"):
        VLLMBackend().build_generation_request(req, with_lora=False, version=0)


def test_placeholder_guard_accepts_a_tokenizer_from_the_processor():
    """Test that a request carrying only a processor is still validated."""

    class _Processor:
        image_token = "<|image_pad|>"
        tokenizer = _QwenLikeTokenizer()

    req = _vision_request(GenerationHyperparameters(max_new_tokens=8))
    req.tokenizer = None
    req.processor = _Processor()

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert payload["sampling_params"]["bad_words"] == ["<|image_pad|>"]


def test_text_requests_do_not_ban_media_placeholders():
    """Test that the text path is not burdened with a media-only restriction."""
    req = ModelRequest(
        input_ids=[11], gconfig=GenerationHyperparameters(max_new_tokens=4)
    )

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert "bad_words" not in payload["sampling_params"]


def test_parse_rejects_tokens_without_logprobs():
    """Test that a response carrying tokens but no logprobs is an error.

    Behaviour logprobs are required training data. Only comparing lengths when
    logprobs are non-empty would let such a response through with the two
    sequences silently unmatched.
    """
    response = {
        "choices": [{"finish_reason": "stop", "token_ids": [5, 6], "logprobs": None}]
    }

    with pytest.raises(ValueError, match="parallel"):
        VLLMBackend().parse_generation_response(response)


def test_parse_accepts_an_abort_with_neither_tokens_nor_logprobs():
    """Test that an aborted request with no output is still valid.

    Both sequences are empty, so the parallel-length rule holds.
    """
    response = {
        "choices": [{"finish_reason": "abort", "token_ids": [], "logprobs": None}]
    }

    result = VLLMBackend().parse_generation_response(response)

    assert result.output_tokens == []
    assert result.output_logprobs == []
    assert result.stop_reason == "abort"


def test_collapsed_prompt_with_wrong_placeholder_count_fails_client_side():
    """Test that a mismatched placeholder count is caught before sending.

    vLLM replaces one placeholder per media item; a different count makes its
    renderer assert, which surfaces as an opaque HTTP 500 with the exact-token
    diagnostic never reached, because rendering fails first.
    """
    from transformers import AutoTokenizer  # noqa: F401  (documents intent)

    class _Tok:
        def convert_tokens_to_ids(self, token):
            return {"<|image_pad|>": IMAGE_PAD, "<|video_pad|>": 151656}.get(token)

        def convert_ids_to_tokens(self, token_id):
            return {IMAGE_PAD: "<|image_pad|>", 151656: "<|video_pad|>"}.get(token_id)

    req = _vision_request(GenerationHyperparameters(max_new_tokens=4))
    req.tokenizer = _Tok()
    req.collapsed_input_ids = [11, 12]  # no placeholder at all

    with pytest.raises(ValueError, match="media placeholder"):
        VLLMBackend().build_generation_request(req, with_lora=False, version=0)


def test_matching_placeholder_count_passes_the_guard():
    """Test that a correctly built collapsed prompt is not obstructed."""

    class _Tok:
        def convert_tokens_to_ids(self, token):
            return {"<|image_pad|>": IMAGE_PAD, "<|video_pad|>": 151656}.get(token)

        def convert_ids_to_tokens(self, token_id):
            return {IMAGE_PAD: "<|image_pad|>", 151656: "<|video_pad|>"}.get(token_id)

    req = _vision_request(GenerationHyperparameters(max_new_tokens=4))
    req.tokenizer = _Tok()

    payload = (
        VLLMBackend().build_generation_request(req, with_lora=False, version=0).payload
    )

    assert payload["token_ids"] == req.collapsed_input_ids


def test_vllm_parse_generation_response_preserves_request_timing_metrics():
    """Per-request vLLM timings should survive native response parsing."""
    response = {
        "request_id": "generate-tokens-cmpl-timing",
        "choices": [
            {
                "finish_reason": "stop",
                "token_ids": [101, 102],
                "logprobs": {
                    "content": [
                        {"token": "a", "logprob": -0.1},
                        {"token": "b", "logprob": -0.2},
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 128, "completion_tokens": 2},
        "metrics": {
            "time_to_first_token_ms": 42.0,
            "generation_time_ms": 8.0,
            "queue_time_ms": 12.0,
            "mean_itl_ms": 4.0,
            "tokens_per_second": 250.0,
            "cached_prompt_tokens": 96,
        },
    }

    result = VLLMBackend().parse_generation_response(response)

    assert result.output_tokens == [101, 102]
    assert result.output_logprobs == [-0.1, -0.2]
    assert result.timing["vllm_request_id"] == "generate-tokens-cmpl-timing"
    assert result.timing["prompt_tokens"] == 128
    assert result.timing["time_to_first_token_ms"] == 42.0
    assert result.timing["queue_time_ms"] == 12.0
    assert result.timing["cached_prompt_tokens"] == 96


def test_vllm_request_output_metrics_are_exported():
    """AReaL should expose metrics omitted by the vLLM response model."""
    from types import SimpleNamespace

    from areal.engine.vllm_ext.areal_vllm_server import (
        _extract_request_timing_metrics,
    )

    metrics = SimpleNamespace(
        queued_ts=10.0,
        scheduled_ts=12.0,
        first_token_ts=15.0,
        last_token_ts=25.0,
        first_token_latency=6.0,
        num_generation_tokens=11,
    )

    result = _extract_request_timing_metrics(
        [SimpleNamespace(metrics=metrics, num_cached_tokens=96)]
    )

    assert result["queue_time_ms"] == 2000.0
    assert result["time_to_first_token_ms"] == 3000.0
    assert result["arrival_to_first_token_ms"] == 6000.0
    assert result["prefill_time_ms"] == 3000.0
    assert result["decode_time_ms"] == 10000.0
    assert result["generation_time_ms"] == 10000.0
    assert result["mean_itl_ms"] == 1000.0
    assert result["tokens_per_second"] == pytest.approx(11 / 13)
    assert result["decode_tokens_per_second"] == 1.0
    assert result["cached_prompt_tokens"] == 96
    assert result["engine_queued_ts_monotonic_s"] == 10.0
    assert result["engine_scheduled_ts_monotonic_s"] == 12.0
    assert result["engine_first_token_ts_monotonic_s"] == 15.0
    assert result["engine_last_token_ts_monotonic_s"] == 25.0


def test_vllm_request_output_metrics_tolerate_missing_cache_count():
    """Older vLLM releases may not expose per-request cache-hit tokens."""
    from types import SimpleNamespace

    from areal.engine.vllm_ext.areal_vllm_server import (
        _extract_request_timing_metrics,
    )

    metrics = SimpleNamespace(
        queued_ts=10.0,
        scheduled_ts=12.0,
        first_token_ts=15.0,
        last_token_ts=25.0,
        first_token_latency=6.0,
        num_generation_tokens=11,
    )

    result = _extract_request_timing_metrics([SimpleNamespace(metrics=metrics)])

    assert "cached_prompt_tokens" not in result


def test_engine_ttft_uses_only_first_resumed_segment():
    """Engine TTFT should not sum first-token latency after pause/resume."""
    from areal.infra.remote_inf_engine import _first_token_latency_seconds

    result = _first_token_latency_seconds(
        request_started=10.0,
        first_http_started=12.0,
        request_timings=[
            {"time_to_first_token_ms": 3000.0},
            {"time_to_first_token_ms": 7000.0},
        ],
        fallback=99.0,
    )

    assert result == 5.0


def test_token_in_out_response_receives_captured_metrics(monkeypatch):
    """The native generate response uses request_id rather than OpenAI id."""
    from fastapi.responses import JSONResponse

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.setenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", "1")
    request_id = "generate-tokens-request-1"
    areal_vllm_server._request_timing_metrics[request_id] = {
        "time_to_first_token_ms": 12.0,
        "decode_time_ms": 34.0,
    }

    response = areal_vllm_server._attach_request_timing(
        JSONResponse({"request_id": request_id, "choices": []})
    )

    assert b'"time_to_first_token_ms":12.0' in response.body
    assert b'"decode_time_ms":34.0' in response.body
    assert request_id not in areal_vllm_server._request_timing_metrics


def test_vllm_observability_defaults_enable_both_flags(monkeypatch):
    """AReaL should enable detailed collection without changing its YAML schema."""
    from argparse import ArgumentParser, BooleanOptionalAction

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.delenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", raising=False)
    parser = ArgumentParser()
    parser.add_argument(
        "--enable-logging-iteration-details", action=BooleanOptionalAction
    )
    parser.add_argument("--enable-per-request-metrics", action=BooleanOptionalAction)

    areal_vllm_server._configure_observability_defaults(parser)
    args = parser.parse_args([])

    assert args.enable_logging_iteration_details is True
    assert args.enable_per_request_metrics is True
    assert areal_vllm_server._per_request_metrics_enabled() is True


def test_vllm_observability_defaults_respect_explicit_cli_overrides(monkeypatch):
    """Native negative flags must still disable the wrapper's defaults."""
    from argparse import ArgumentParser, BooleanOptionalAction

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.delenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", raising=False)
    parser = ArgumentParser()
    parser.add_argument(
        "--enable-logging-iteration-details", action=BooleanOptionalAction
    )
    parser.add_argument("--enable-per-request-metrics", action=BooleanOptionalAction)
    areal_vllm_server._configure_observability_defaults(parser)

    args = parser.parse_args(
        ["--no-enable-logging-iteration-details", "--no-enable-per-request-metrics"]
    )

    assert args.enable_logging_iteration_details is False
    assert args.enable_per_request_metrics is False


def test_vllm_observability_defaults_respect_legacy_environment_override(monkeypatch):
    """The existing environment switch remains a supported opt-out."""
    from argparse import ArgumentParser, BooleanOptionalAction

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.setenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", "0")
    parser = ArgumentParser()
    parser.add_argument("--enable-per-request-metrics", action=BooleanOptionalAction)
    areal_vllm_server._configure_observability_defaults(parser)

    assert parser.parse_args([]).enable_per_request_metrics is False
    assert parser.parse_args(
        ["--enable-per-request-metrics"]
    ).enable_per_request_metrics


def test_vllm_observability_defaults_tolerate_older_parsers(monkeypatch):
    """Unsupported flags must not be injected into an older vLLM namespace."""
    from argparse import ArgumentParser

    from areal.engine.vllm_ext import areal_vllm_server

    warnings = []
    monkeypatch.delenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", raising=False)
    monkeypatch.setattr(
        areal_vllm_server.logger, "warning", lambda *args: warnings.append(args)
    )
    parser = ArgumentParser()

    areal_vllm_server._configure_observability_defaults(parser)

    assert vars(parser.parse_args([])) == {}
    assert len(warnings) == 1
    assert areal_vllm_server._per_request_metrics_enabled() is True


def test_request_timing_preserves_native_metrics_and_logs_json(monkeypatch):
    """The compatibility shim must not overwrite native metric definitions."""
    import json

    from fastapi.responses import JSONResponse

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.delenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", raising=False)
    monkeypatch.setattr(areal_vllm_server.time, "time_ns", lambda: 123456789)
    logged = []
    monkeypatch.setattr(
        areal_vllm_server.logger, "info", lambda *args: logged.append(args)
    )
    request_id = "request-native-metrics"
    areal_vllm_server._request_timing_metrics[request_id] = {
        "mean_itl_ms": 7.0,
        "tokens_per_second": 999.0,
        "decode_time_ms": 35.0,
        "arrival_to_first_token_ms": 20.0,
    }
    original = JSONResponse(
        {
            "id": request_id,
            "model": "test-model",
            "choices": [{"finish_reason": "length"}],
            "usage": {"prompt_tokens": 128, "completion_tokens": 6},
            "metrics": {"mean_itl_ms": 7.0, "tokens_per_second": 120.0},
        },
        headers={"x-request-id": request_id},
    )

    response = areal_vllm_server._attach_request_timing(original)
    content = json.loads(response.body)
    log_format, log_json = logged[0]
    record = json.loads(log_json)

    assert content["metrics"]["tokens_per_second"] == 120.0
    assert content["metrics"]["decode_time_ms"] == 35.0
    assert response.headers["x-request-id"] == request_id
    assert int(response.headers["content-length"]) == len(response.body)
    assert request_id not in areal_vllm_server._request_timing_metrics
    assert log_format == "AReaL request metrics: %s"
    assert record["schema_version"] == 1
    assert record["request_id"] == request_id
    assert record["recorded_at_unix_ns"] == 123456789
    assert record["usage"] == content["usage"]
    assert record["finish_reasons"] == ["length"]
    assert record["metrics"] == content["metrics"]


@pytest.mark.parametrize("metrics_enabled", [True, False])
def test_r3_response_encodes_once_without_json_roundtrip(monkeypatch, metrics_enabled):
    """Large routed-expert payloads stay structured until the final response."""
    import json

    from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
        GenerateTokensResponse,
    )

    from areal.engine.vllm_ext import areal_vllm_server as server

    loads = json.loads
    monkeypatch.setenv(
        "AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", str(int(metrics_enabled))
    )
    request_id = "r3-one-encode"
    routes = "QUJD" * 4096
    response = GenerateTokensResponse(
        request_id=request_id,
        choices=[{"index": 0, "token_ids": [42], "routed_experts": routes}],
    )
    if metrics_enabled:
        server._request_timing_metrics[request_id] = {"prefill_time_ms": 12.0}

    def unexpected_json(*args, **kwargs):
        raise AssertionError("R3 response must not encode or parse a JSONResponse")

    monkeypatch.setattr(server.json, "loads", unexpected_json)
    monkeypatch.setattr(server.JSONResponse, "render", unexpected_json)
    renders = []
    original_render = server.ORJSONResponse.render

    def render(self, content):
        renders.append(content)
        return original_render(self, content)

    monkeypatch.setattr(server.ORJSONResponse, "render", render)
    result = server._attach_request_timing(response)
    assert len(renders) == 1
    content = loads(result.body)
    assert content["choices"][0]["routed_experts"] == routes
    assert int(result.headers["content-length"]) == len(result.body)
    if metrics_enabled:
        assert content["metrics"] == {"prefill_time_ms": 12.0}
    assert request_id not in server._request_timing_metrics


@pytest.mark.asyncio
@pytest.mark.parametrize("r3,stream", [(False, False), (True, True), (True, False)])
async def test_r3_generate_fast_path_preserves_other_modes(monkeypatch, r3, stream):
    """Only non-streaming R3 calls bypass the already-encoded native response."""
    import inspect

    from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
        GenerateTokensResponse,
    )

    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", "0")
    original = server.JSONResponse({"native": True})
    native = AsyncMock(return_value=original)
    structured = GenerateTokensResponse(
        request_id="r3-fast-path", choices=[{"index": 0, "token_ids": [42]}]
    )
    serving = AsyncMock(return_value=structured)
    monkeypatch.setattr(server, "original_generate", native)
    request = SimpleNamespace(stream=stream)
    raw = SimpleNamespace(
        headers={},
        app=SimpleNamespace(
            state=SimpleNamespace(
                vllm_config=SimpleNamespace(
                    aux_output_config=SimpleNamespace(
                        enable_return_routed_experts=r3,
                    )
                ),
                serving_tokens=SimpleNamespace(serve_tokens=serving),
            )
        ),
    )
    result = await inspect.unwrap(server.generate)(request, raw)
    if r3 and not stream:
        serving.assert_awaited_once_with(request, raw)
        native.assert_not_awaited()
        assert result.body == server.ORJSONResponse(structured.model_dump()).body
    else:
        native.assert_awaited_once_with(request, raw)
        serving.assert_not_awaited()
        assert result is original


@pytest.mark.asyncio
async def test_r3_generate_error_preserves_status_and_pd_active_count(monkeypatch):
    """R3 errors retain the native payload and release PD admission accounting."""
    import inspect

    from areal.engine.vllm_ext import areal_vllm_server as server

    monkeypatch.setattr(server, "_pd_active_requests", 0)
    monkeypatch.setattr(server, "_pd_policy_version", 3)
    error = server.ErrorResponse(
        error={"message": "invalid", "type": "BadRequestError", "code": 400}
    )
    raw = SimpleNamespace(
        headers={"X-Areal-Policy-Version": "3"},
        app=SimpleNamespace(
            state=SimpleNamespace(
                vllm_config=SimpleNamespace(
                    aux_output_config=SimpleNamespace(enable_return_routed_experts=True)
                ),
                serving_tokens=SimpleNamespace(
                    serve_tokens=AsyncMock(return_value=error)
                ),
            )
        ),
    )
    result = await inspect.unwrap(server.generate)(SimpleNamespace(stream=False), raw)
    assert result.status_code == 400
    assert result.body == server.JSONResponse(error.model_dump()).body
    assert server._pd_active_requests == 0


def test_request_timing_logs_native_metrics_without_shim(monkeypatch):
    """Already-native responses should be saved even without captured output."""
    import json

    from fastapi.responses import JSONResponse

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.delenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", raising=False)
    logged = []
    monkeypatch.setattr(
        areal_vllm_server.logger, "info", lambda *args: logged.append(args)
    )
    native = {"mean_itl_ms": None, "tokens_per_second": 5.0}

    response = areal_vllm_server._attach_request_timing(
        JSONResponse({"id": "native-only", "metrics": native})
    )

    assert json.loads(response.body)["metrics"] == native
    assert len(logged) == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_request_timing_missing_metrics_does_not_log_or_modify_response(
    monkeypatch, enabled
):
    """Absent/disabled metrics must not manufacture a timing record."""
    from fastapi.responses import JSONResponse

    from areal.engine.vllm_ext import areal_vllm_server

    monkeypatch.setenv("AREAL_VLLM_ENABLE_PER_REQUEST_METRICS", "1" if enabled else "0")
    logged = []
    monkeypatch.setattr(
        areal_vllm_server.logger, "info", lambda *args: logged.append(args)
    )
    original = JSONResponse({"request_id": "no-metrics", "choices": []})

    assert areal_vllm_server._attach_request_timing(original) is original
    assert logged == []


@pytest.mark.parametrize("multiple_prompts", [True, False])
def test_request_timing_does_not_attribute_multiple_streams_to_one_request(
    multiple_prompts,
):
    """Batched prompts and n>1 must not inherit the first stream's timing."""
    from types import SimpleNamespace

    from areal.engine.vllm_ext.areal_vllm_server import _extract_request_timing_metrics

    output = SimpleNamespace(
        metrics=SimpleNamespace(first_token_ts=10.0, last_token_ts=20.0),
        outputs=[SimpleNamespace(token_ids=[1, 2])],
    )
    batch = [output, output] if multiple_prompts else [output]
    if not multiple_prompts:
        output.outputs *= 2

    assert _extract_request_timing_metrics(batch) == {}


def test_vllm_parse_generation_response_keeps_existing_arrival_ttft_semantics():
    """Enabling native metrics must not remove queueing from engine TTFT."""
    response = {
        "request_id": "request-native-ttft",
        "choices": [{"finish_reason": "stop", "token_ids": [], "logprobs": None}],
        "metrics": {
            "time_to_first_token_ms": 30.0,
            "arrival_to_first_token_ms": 50.0,
            "queue_time_ms": 20.0,
            "prefill_time_ms": 30.0,
        },
    }

    result = VLLMBackend().parse_generation_response(response)

    assert result.timing["time_to_first_token_ms"] == 50.0
    assert result.timing["scheduled_to_first_token_ms"] == 30.0
    assert response["metrics"]["time_to_first_token_ms"] == 30.0


def test_request_timing_single_token_has_no_derived_itl():
    """The first output token alone provides no decode-token interval."""
    from types import SimpleNamespace

    from areal.engine.vllm_ext.areal_vllm_server import _extract_request_timing_metrics

    output = SimpleNamespace(
        metrics=SimpleNamespace(
            queued_ts=10.0,
            scheduled_ts=11.0,
            first_token_ts=12.0,
            last_token_ts=12.0,
            first_token_latency=2.0,
            num_generation_tokens=1,
        ),
        outputs=[SimpleNamespace(token_ids=[101])],
    )

    result = _extract_request_timing_metrics([output])

    assert result["time_to_first_token_ms"] == 1000.0
    assert result["arrival_to_first_token_ms"] == 2000.0
    assert result["decode_time_ms"] == 0.0
    assert result["tokens_per_second"] == 1.0
    assert "mean_itl_ms" not in result
    assert "decode_tokens_per_second" not in result
