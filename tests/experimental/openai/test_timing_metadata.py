"""Tests for request/session timing metadata exported with agent trajectories."""

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.proxy.server import SessionData, SetRewardRequest
from areal.experimental.openai.types import InteractionWithTokenLogpReward


def _interaction(
    interaction_id: str,
    messages: list[dict],
    output_message: dict,
    *,
    request_started_at_ns: int,
    request_finished_at_ns: int,
) -> InteractionWithTokenLogpReward:
    response = ModelResponse(
        input_tokens=[1, 2],
        output_tokens=[3],
        output_logprobs=[-0.1],
        output_versions=[0],
        timing={
            "proxy_request_started_at_ns": request_started_at_ns,
            "proxy_request_finished_at_ns": request_finished_at_ns,
            "vllm_queue_time_ms": 2.0,
            "vllm_prefill_and_first_token_ms": 3.0,
            "vllm_generation_time_ms": 4.0,
        },
    )
    interaction = InteractionWithTokenLogpReward(
        model_response=response,
        messages=messages,
        output_message_list=[output_message],
        chat_template_type="concat",
    )
    interaction.interaction_id = interaction_id
    return interaction


def test_concat_timing_path_records_tool_gap_and_session_bounds():
    """A child leaf should export parent timing plus the intervening tool gap."""
    cache = InteractionCache(session_id="session-1", session_started_at_ns=100_000_000)
    parent_messages = [{"role": "user", "content": "fix it"}]
    parent_output = {"role": "assistant", "content": "call tool"}
    parent = _interaction(
        "parent",
        parent_messages,
        parent_output,
        request_started_at_ns=200_000_000,
        request_finished_at_ns=300_000_000,
    )
    cache["parent"] = parent

    child = _interaction(
        "child",
        [
            *parent_messages,
            parent_output,
            {"role": "tool", "content": "done"},
        ],
        {"role": "assistant", "content": "finished"},
        request_started_at_ns=450_000_000,
        request_finished_at_ns=500_000_000,
    )
    cache["child"] = child
    cache.session_finished_at_ns = 700_000_000

    exported = cache.export_interactions(style="concat")
    tensor_dict = exported["child"].to_tensor_dict()
    timing_path = tensor_dict["request_timings"][0]

    assert [item["interaction_id"] for item in timing_path] == ["parent", "child"]
    assert timing_path[0]["session_startup_before_first_request_ms"] == 100.0
    assert timing_path[1]["tool_or_sandbox_gap_before_request_ms"] == 150.0
    assert tensor_dict["session_timings"][0]["session_total_ms"] == 600.0
    assert (
        tensor_dict["session_timings"][0]["session_tail_after_last_response_ms"]
        == 200.0
    )


def test_final_reward_snapshot_retains_finished_session_timing(monkeypatch):
    session = SessionData("session")
    session.completions.session_started_at_ns = 100_000_000
    session.completions["turn"] = _interaction(
        "turn",
        [{"role": "user", "content": "fix it"}],
        {"role": "assistant", "content": "done"},
        request_started_at_ns=200_000_000,
        request_finished_at_ns=300_000_000,
    )
    session.set_reward(SetRewardRequest(reward=1.0, final_task_reward=True))
    monkeypatch.setattr(
        "areal.experimental.openai.proxy.server.time.time_ns", lambda: 700_000_000
    )
    session.finish()
    exported = session.export_interactions(discount=1.0, style="concat")
    timings = exported["turn"].to_tensor_dict()["session_timings"][0]
    assert timings["session_total_ms"] == 600.0
    assert timings["session_tail_after_last_response_ms"] == 400.0


def test_request_metrics_survive_trajectory_diagnostic_export():
    """Raw request observations must stay available outside training tensors."""
    import json

    interaction = _interaction(
        "request-metrics",
        [{"role": "user", "content": "test"}],
        {"role": "assistant", "content": "done"},
        request_started_at_ns=200_000_000,
        request_finished_at_ns=300_000_000,
    )
    request_metrics = {
        "policy_version": 3,
        "finish_reason": "abort",
        "vllm_request_id": "generate-request-1",
        "server_addr": "127.0.0.1:8000",
        "client_http_started_at_ns": 210_000_000,
        "client_http_finished_at_ns": 290_000_000,
        "mean_itl_ms": 12.5,
        "scheduled_to_first_token_ms": 20.0,
        "engine_first_token_ts_monotonic_s": 10.0,
        "engine_last_token_ts_monotonic_s": 10.0125,
        "pd_segment_id": "segment-1",
        "pd_prefill_request_id": "pd-p-segment-1",
        "pd_decode_request_id": "pd-d-segment-1",
        "pd_prefill_response_id": "generate-tokens-pd-p-segment-1",
        "pd_decode_response_id": "generate-tokens-pd-d-segment-1",
        "pd_kv_remote_request_id": "generate-tokens-pd-p-segment-1-engine-0",
        "pd_kv_remote_engine_id": "prefill-engine-0",
        "pd_kv_transfer_id": "transfer-1",
        "pd_prefill_metrics": {
            "queue_time_ms": 10,
            "prefill_time_ms": 20,
            "cached_prompt_tokens": 0,
            "engine_scheduled_ts_monotonic_s": 9.0,
        },
        "pd_prefill_usage": {
            "prompt_tokens": 100,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }
    interaction.model_response.timing["vllm_requests"] = [request_metrics]

    tensor_dict = interaction.to_tensor_dict()
    exported = json.loads(json.dumps(tensor_dict["request_timings"][0]))

    assert exported[0]["vllm_requests"] == [request_metrics]


def test_concat_session_diagnostics_keep_discarded_branch_without_training_it():
    """Export all completed request diagnostics while training only the last chain."""
    from areal.experimental.openai.proxy.server import (
        SessionData,
        StartSessionRequest,
        deserialize_interactions,
        serialize_interactions,
    )

    session = SessionData(
        "task-0",
        start_request=StartSessionRequest(task_id="task", request_id="start-a"),
    )
    messages = [{"role": "user", "content": "fix it"}]
    output = {"role": "assistant", "content": "call tool"}
    parent = _interaction(
        "parent",
        messages,
        output,
        request_started_at_ns=200_000_000,
        request_finished_at_ns=300_000_000,
    )
    session.completions["parent"] = parent
    discarded = _interaction(
        "discarded",
        [*messages, output, {"role": "tool", "content": "branch A"}],
        {"role": "assistant", "content": "discard me"},
        request_started_at_ns=400_000_000,
        request_finished_at_ns=500_000_000,
    )
    discarded.model_response.input_tokens = [1, 2, 3, 4]
    discarded.model_response.output_tokens = [5]
    discarded.model_response.timing["vllm_requests"] = [
        {
            "pd_segment_id": "discarded-segment",
            "policy_version": 3,
            "finish_reason": "stop",
        }
    ]
    session.completions["discarded"] = discarded
    kept = _interaction(
        "kept",
        [*messages, output, {"role": "tool", "content": "branch B"}],
        {"role": "assistant", "content": "keep me"},
        request_started_at_ns=600_000_000,
        request_finished_at_ns=700_000_000,
    )
    kept.model_response.input_tokens = [1, 2, 3, 6]
    kept.model_response.output_tokens = [7]
    kept.reward = 1.0
    session.completions["kept"] = kept
    incomplete = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": "pending"}]
    )
    session.completions["pending"] = incomplete

    assert session.completions.completed_view().session_uid == "task-0/start-a"
    exported = session.export_interactions(discount=1.0, style="concat")
    restored = deserialize_interactions(serialize_interactions(exported))
    data = restored["kept"].to_tensor_dict()

    assert list(exported) == ["kept"]
    assert data["input_ids"].tolist() == [[1, 2, 3, 6, 7]]
    assert data["loss_mask"].tolist() == [[0, 0, 1, 0, 1]]
    assert [r["interaction_id"] for r in data["request_timings"][0]] == [
        "parent",
        "kept",
    ]
    timing = data["session_timings"][0]
    assert timing["session_uid"] == "task-0/start-a"
    other_session = SessionData(
        "task-0",
        start_request=StartSessionRequest(task_id="task", request_id="start-b"),
    )
    assert timing["session_uid"] != other_session.completions.session_uid
    assert [r["interaction_id"] for r in timing["discarded_request_timings"]] == [
        "discarded"
    ]
    assert timing["discarded_request_timings"][0]["parent_interaction_id"] == "parent"
    assert (
        timing["discarded_request_timings"][0]["vllm_requests"]
        == discarded.model_response.timing["vllm_requests"]
    )
