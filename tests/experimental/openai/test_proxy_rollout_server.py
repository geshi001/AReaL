"""Unit tests for the proxy rollout server's session key handling."""

from __future__ import annotations

import asyncio
import errno
import inspect
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import torch
from tenacity import stop_after_attempt, wait_none

from areal.api.cli_args import AgentConfig, GenerationHyperparameters
from areal.experimental.openai.proxy import client_session as client_session_module
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import SessionData, deserialize_interactions
from areal.experimental.openai.proxy.tensor_reference import (
    GroupTensorStoreRegistry,
    SharedTensorResolver,
)
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.processor_cache import ProcessorCacheRegistry
from areal.infra.rpc.serialization import deserialize_value

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ADMIN_KEY = "test-admin-key"


@pytest.mark.parametrize("fail_serving", [False, True])
def test_main_reserves_listener_before_name_resolve(monkeypatch, fail_serving):
    """Ray initialization cannot take the HTTP socket; shutdown releases it."""
    args = SimpleNamespace(
        host="127.0.0.1",
        port=0,
        experiment_name="proxy-port-test",
        trial_name="trial",
        role="proxy-rollout",
        worker_index=0,
        name_resolve_type="ray",
        nfs_record_root="unused",
        etcd3_addr="unused",
    )
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    monkeypatch.setattr(
        srv.argparse.ArgumentParser, "parse_known_args", lambda self: (args, [])
    )
    monkeypatch.setattr(srv, "_allocated_ports", set())
    events = []
    bound_sockets = []

    def reconfigure(config):
        with socket.socket() as other:
            with pytest.raises(OSError) as exc:
                other.bind((args.host, srv._server_port))
        assert exc.value.errno == errno.EADDRINUSE
        events.append("resolve")

    def register(key, address, replace):
        assert address == f"{args.host}:{srv._server_port}"
        assert replace
        events.append("register")

    def serve(*, sockets):
        bound_sockets.extend(sockets)
        assert sockets[0].getsockname()[1] == srv._server_port
        assert sockets[0].getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        events.append("serve")
        if fail_serving:
            raise RuntimeError("serve failed")

    server = MagicMock()
    server.run.side_effect = serve
    monkeypatch.setattr(srv.uvicorn, "Server", lambda config: server)
    monkeypatch.setattr(srv.name_resolve, "reconfigure", reconfigure)
    monkeypatch.setattr(srv.name_resolve, "add", register)
    cleanup = MagicMock()
    monkeypatch.setattr(srv, "cleanup_engine", cleanup)

    if fail_serving:
        with pytest.raises(RuntimeError, match="serve failed"):
            srv.main()
    else:
        srv.main()

    assert events == ["resolve", "register", "serve"]
    assert bound_sockets[0].fileno() == -1
    cleanup.assert_called_once_with()


@pytest.fixture(autouse=True)
def _reset_server_globals(monkeypatch):
    """Reset all module-level globals before each test."""
    monkeypatch.setattr(srv, "_session_cache", {})
    monkeypatch.setattr(srv, "_session_start_requests", {})
    monkeypatch.setattr(srv, "_api_key_to_session", {})
    monkeypatch.setattr(srv, "_session_to_api_key", {})
    monkeypatch.setattr(srv, "_capacity", 0)
    monkeypatch.setattr(srv, "_admin_api_key", _ADMIN_KEY)
    monkeypatch.setattr(srv, "_lock", threading.Lock())
    monkeypatch.setattr(srv, "_last_cleanup_time", 0.0)
    monkeypatch.setattr(srv, "_processor_cache_registry", ProcessorCacheRegistry())
    monkeypatch.setattr(srv, "_group_tensor_store_registry", GroupTensorStoreRegistry())
    monkeypatch.setattr(
        srv,
        "_generation_params",
        {
            "max_completion_tokens": 16384,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": int(1e8),
        },
    )


httpx = pytest.importorskip("httpx")

_transport = httpx.ASGITransport(app=srv.app)


def _client():
    return httpx.AsyncClient(transport=_transport, base_url="http://testserver")


def _create_fn_with_token_aliases() -> AsyncMock:
    async def create(
        *,
        messages=None,
        input=None,
        max_tokens=None,
        max_completion_tokens=None,
        max_output_tokens=None,
        temperature=None,
        top_p=None,
        top_k=None,
        areal_cache=None,
    ): ...

    create_fn = AsyncMock(return_value="ok")
    create_fn.__signature__ = inspect.signature(create)
    return create_fn


def test_agent_sampling_defaults_match_generation_hyperparameters():
    agent = AgentConfig(agent_cls_path="tests.experimental.openai.utils.SimpleAgent")
    generation = GenerationHyperparameters()

    assert agent.temperature == generation.temperature
    assert agent.top_p == generation.top_p
    assert agent.top_k == generation.top_k
    assert agent.max_completion_tokens == generation.max_new_tokens


def test_anthropic_translation_defers_message_preprocessing(monkeypatch):
    adapter = MagicMock()
    adapter.translate_completion_input_params.return_value = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    }
    preprocessor = MagicMock()
    monkeypatch.setattr(srv, "_get_anthropic_adapter", lambda: adapter)
    monkeypatch.setattr(srv, "_message_preprocessors", [preprocessor])

    translated = srv._translate_anthropic_to_openai_request({"messages": []})

    assert translated["messages"] == [{"role": "user", "content": "hello"}]
    preprocessor.assert_not_called()


def _admin_headers():
    return {"Authorization": f"Bearer {_ADMIN_KEY}"}


def test_openai_proxy_without_litellm():
    # Start with a fresh module cache so earlier tests cannot mask eager imports.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, sys\n"
            "sys.modules['litellm'] = None\n"
            f"from {__name__} import _exercise_openai_routes\n"
            "asyncio.run(_exercise_openai_routes())",
        ],
        check=True,
        timeout=90,
    )


async def _exercise_openai_routes():
    srv._openai_client = Mock()
    srv._openai_client.chat.completions.create = AsyncMock(
        return_value=srv.ChatCompletion(
            id="chat",
            object="chat.completion",
            created=0,
            model="test",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        )
    )
    srv._openai_client.responses.create = AsyncMock(
        return_value={
            "id": "resp",
            "object": "response",
            "created_at": 0,
            "model": "test",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    srv._api_key_to_session["test-key"] = "session"
    srv._session_cache["session"] = SessionData("session")
    headers = {"Authorization": "Bearer test-key"}
    async with _client() as client:
        chat = await client.post(
            "/chat/completions",
            headers=headers,
            json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        )
        response = await client.post(
            "/responses", headers=headers, json={"model": "test", "input": "hi"}
        )
    assert chat.status_code == 200, chat.text
    assert response.status_code == 200, response.text
    assert chat.json()["id"] == "chat"
    assert response.json()["id"] == "resp"


def test_anthropic_request_loads_litellm_adapter():
    request = {
        "model": "test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
    }
    translated = srv._translate_anthropic_to_openai_request(request)
    assert translated["messages"] == request["messages"]
    assert translated["max_tokens"] == 8


def test_session_watchdog_status_tracks_idle_and_terminal_response():
    session = SessionData(session_id="watchdog")

    assert session.watchdog_status()["idle_seconds"] == 0.0
    assert session.watchdog_status()["terminal_seconds"] is None
    assert session.watchdog_status()["active_requests"] == 0

    lease = session.start_generation_request()
    session.record_generation(finish_reason="stop", has_tool_calls=False)
    status = session.watchdog_status()

    assert status["idle_seconds"] >= 0.0
    assert status["terminal_seconds"] is not None
    assert status["terminal_seconds"] >= 0.0
    assert status["active_requests"] == 1

    lease.close()
    assert session.watchdog_status()["active_requests"] == 0


def test_generation_request_lease_closes_once_with_concurrent_request():
    session = SessionData(session_id="concurrent-watchdog")
    first = session.start_generation_request()
    second = session.start_generation_request()

    first.close()
    first.close()
    assert session.watchdog_status()["active_requests"] == 1

    second.close()
    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
async def test_session_status_endpoint_uses_session_key(monkeypatch):
    monkeypatch.setattr(srv, "_capacity", 1)
    async with _client() as client:
        started = await client.post(
            "/rl/start_session",
            headers=_admin_headers(),
            json={"task_id": "watchdog"},
        )
        api_key = started.json()["api_key"]
        response = await client.post(
            "/rl/session_status",
            headers={"Authorization": f"Bearer {api_key}"},
            json={},
        )

    assert response.status_code == 200
    assert response.json() == {
        "idle_seconds": 0.0,
        "terminal_seconds": None,
        "active_requests": 0,
    }


# ---------------------------------------------------------------------------
# Tests: idempotent session starts and API key handling
# ---------------------------------------------------------------------------


class TestStartSessionIdempotency:
    @pytest.mark.asyncio
    async def test_client_lost_start_response_retries_without_consuming_capacity(
        self, monkeypatch
    ):
        """The server commits the first start, but its response never arrives."""
        monkeypatch.setattr(srv, "_capacity", 1)
        request_ids = []
        async with _client() as client:

            async def post_json(session, url, payload, headers):
                body = payload.model_dump()
                request_ids.append(body["request_id"])
                response = await client.post(url, json=body, headers=headers)
                response.raise_for_status()
                if len(request_ids) == 1:
                    raise TimeoutError("response lost after session creation")
                return response.json()

            monkeypatch.setattr(client_session_module, "post_json", post_json)
            monkeypatch.setattr(
                client_session_module,
                "_start_session",
                client_session_module._start_session.retry_with(
                    wait=wait_none(), stop=stop_after_attempt(2)
                ),
            )
            proxy = client_session_module.OpenAIProxyClient(
                session=MagicMock(),
                base_url="http://testserver",
                task_id="group",
                admin_api_key=_ADMIN_KEY,
            )
            await proxy.__aenter__()

        assert len(request_ids) == 2
        assert request_ids[0] and request_ids[0] == request_ids[1]
        assert srv._capacity == 0
        assert len(srv._session_cache) == 1
        assert srv._session_to_api_key[proxy.session_id] == proxy.session_api_key

    @pytest.mark.asyncio
    @pytest.mark.parametrize("api_key", [None, "preferred-key"])
    async def test_concurrent_duplicate_starts_return_one_session(
        self, monkeypatch, api_key
    ):
        """Concurrent replays succeed even after the only grant is consumed."""
        monkeypatch.setattr(srv, "_capacity", 1)
        body = {
            "task_id": "group",
            "request_id": "same-start",
            "api_key": api_key,
            "pd_session_index": 23,
        }
        async with _client() as client:
            responses = await asyncio.gather(
                *(
                    client.post(
                        "/rl/start_session", headers=_admin_headers(), json=body
                    )
                    for _ in range(16)
                )
            )

        assert all(response.status_code == 200 for response in responses)
        assert all(response.json() == responses[0].json() for response in responses)
        assert len(srv._session_cache) == 1
        assert next(iter(srv._session_cache.values())).pd_session_index == 23
        assert srv._capacity == 0

    @pytest.mark.asyncio
    async def test_distinct_sample_requests_create_distinct_sessions(self, monkeypatch):
        """Clients sharing a group task ID must generate independent start IDs."""
        monkeypatch.setattr(srv, "_capacity", 16)
        async with _client() as client:

            async def post_json(session, url, payload, headers):
                response = await client.post(
                    url, json=payload.model_dump(), headers=headers
                )
                response.raise_for_status()
                return response.json()

            monkeypatch.setattr(client_session_module, "post_json", post_json)
            proxies = [
                client_session_module.OpenAIProxyClient(
                    session=MagicMock(),
                    base_url="http://testserver",
                    task_id="group",
                    admin_api_key=_ADMIN_KEY,
                    pd_session_index=index,
                )
                for index in range(16)
            ]
            await asyncio.gather(*(proxy.__aenter__() for proxy in proxies))

        assert len({proxy.session_id for proxy in proxies}) == 16
        assert {
            srv._session_cache[proxy.session_id].pd_session_index for proxy in proxies
        } == set(range(16))
        assert len(srv._session_start_requests) == 16
        assert srv._capacity == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("export_before_refresh", [False, True])
    async def test_retired_session_replay_does_not_alias_refreshed_session(
        self, monkeypatch, export_before_refresh
    ):
        """Refresh invalidates old credentials, with or without name reuse."""
        monkeypatch.setattr(srv, "_capacity", 3)
        body = {"task_id": "group", "request_id": "old", "api_key": "reused-key"}
        async with _client() as client:
            first = await client.post(
                "/rl/start_session", headers=_admin_headers(), json=body
            )
            original = first.json()
            ended = await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {original['api_key']}"},
            )
            assert ended.status_code == 200
            if export_before_refresh:
                exported = await client.post(
                    "/export_trajectories",
                    headers=_admin_headers(),
                    json={"session_id": original["session_id"]},
                )
                assert exported.status_code == 200
            fresh = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={**body, "request_id": "new"},
            )
            replay = await client.post(
                "/rl/start_session", headers=_admin_headers(), json=body
            )

        assert fresh.status_code == 200
        assert fresh.json()["api_key"] == original["api_key"]
        assert (
            fresh.json()["session_id"] == original["session_id"]
        ) == export_before_refresh
        assert replay.status_code == 410
        assert srv._capacity == 1
        assert len(srv._session_cache) == (1 if export_before_refresh else 2)

    @pytest.mark.asyncio
    async def test_start_replay_after_session_expiry_is_rejected_without_new_grant(
        self, monkeypatch
    ):
        """Stale cleanup cannot turn a retry into a fresh session creation."""
        monkeypatch.setattr(srv, "_capacity", 2)
        body = {"task_id": "group", "request_id": "expired"}
        async with _client() as client:
            first = await client.post(
                "/rl/start_session", headers=_admin_headers(), json=body
            )
            session = srv._session_cache[first.json()["session_id"]]
            session._last_access_time = (
                time.monotonic() - srv._session_timeout_seconds - 1
            )
            monkeypatch.setattr(srv, "_last_cleanup_time", 0)
            replay = await client.post(
                "/rl/start_session", headers=_admin_headers(), json=body
            )

        assert replay.status_code == 410
        assert srv._capacity == 1
        assert not srv._session_cache
        assert srv._session_start_requests["expired"][1] is not None

    @pytest.mark.asyncio
    async def test_cleanup_removes_old_tombstone_but_keeps_live_request(
        self, monkeypatch
    ):
        """Cleanup bounds retired records without evicting a live request."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "group", "request_id": "live"},
            )
        response, _ = srv._session_start_requests["live"]
        srv._session_start_requests["retired"] = (
            response,
            time.monotonic() - srv._session_timeout_seconds - 1,
        )
        monkeypatch.setattr(srv, "_last_cleanup_time", 0)

        srv._cleanup_stale_sessions()

        assert set(srv._session_start_requests) == {"live"}


class TestStartSessionApiKey:
    @pytest.mark.asyncio
    async def test_uses_provided_api_key(self, monkeypatch):
        """Worker returns the caller-provided key instead of generating one."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "my-preferred-key"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["api_key"] == "my-preferred-key"
        assert srv._api_key_to_session["my-preferred-key"] == data["session_id"]

    @pytest.mark.asyncio
    async def test_generates_key_when_none(self, monkeypatch):
        """No api_key → worker generates a random key (current behaviour)."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
        assert resp.status_code == 200
        key = resp.json()["api_key"]
        assert key != _ADMIN_KEY
        assert len(key) > 10  # random token

    @pytest.mark.asyncio
    async def test_rejects_admin_key_as_session_key(self, monkeypatch):
        """Cannot use the admin key as a session key."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": _ADMIN_KEY},
            )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_cleans_up_finished_session_conflict(self, monkeypatch):
        """Key reuse after a finished session cleans up old mappings."""
        # Pre-seed a finished session with the same key.
        sid_old = "old-session"
        old_session = SessionData(session_id=sid_old)
        old_session.finish()
        srv._session_cache[sid_old] = old_session
        srv._api_key_to_session["reuse-me"] = sid_old
        srv._session_to_api_key[sid_old] = "reuse-me"
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "reuse-me"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["api_key"] == "reuse-me"
        # Old session mapping should be gone; new one present.
        assert srv._api_key_to_session["reuse-me"] == data["session_id"]
        assert data["session_id"] != sid_old

    @pytest.mark.asyncio
    async def test_rejects_active_session_conflict(self, monkeypatch):
        """Key bound to an active (unfinished) session → 409."""
        sid_active = "active-session"
        active_session = SessionData(session_id=sid_active)
        srv._session_cache[sid_active] = active_session
        srv._api_key_to_session["busy-key"] = sid_active
        srv._session_to_api_key[sid_active] = "busy-key"
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "busy-key"},
            )
        assert resp.status_code == 409


@pytest.mark.asyncio
async def test_call_client_create_injects_configured_generation_params(monkeypatch):
    session_id = "sampling-session"
    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache[session_id] = SessionData(session_id=session_id)
    monkeypatch.setattr(
        srv,
        "_generation_params",
        {
            "max_completion_tokens": 4096,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 50,
        },
    )
    create_fn = _create_fn_with_token_aliases()

    result = await srv._call_client_create(
        create_fn=create_fn,
        request={
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.1,
            "top_p": 0.2,
            "top_k": 3,
            "max_tokens": 64,
            "max_completion_tokens": 128,
            "max_output_tokens": 256,
        },
        session_id=session_id,
    )

    assert result == "ok"
    assert create_fn.await_args.kwargs["temperature"] == 0.7
    assert create_fn.await_args.kwargs["top_p"] == 0.8
    assert create_fn.await_args.kwargs["top_k"] == 50
    assert create_fn.await_args.kwargs["max_completion_tokens"] == 4096
    assert "max_tokens" not in create_fn.await_args.kwargs
    assert "max_output_tokens" not in create_fn.await_args.kwargs


@pytest.mark.asyncio
async def test_call_client_create_applies_message_preprocessors_once(monkeypatch):
    session_id = "preprocessor-session"
    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache[session_id] = SessionData(session_id=session_id)

    preprocessor = MagicMock(
        side_effect=lambda messages: [
            {**message, "content": f"normalized: {message['content']}"}
            for message in messages
        ]
    )
    monkeypatch.setattr(srv, "_message_preprocessors", [preprocessor])
    create_fn = _create_fn_with_token_aliases()

    result = await srv._call_client_create(
        create_fn=create_fn,
        request={"messages": [{"role": "system", "content": "original"}]},
        session_id=session_id,
    )

    assert result == "ok"
    preprocessor.assert_called_once_with([{"role": "system", "content": "original"}])
    assert create_fn.await_args.kwargs["messages"] == [
        {"role": "system", "content": "normalized: original"}
    ]


@pytest.mark.asyncio
async def test_call_client_create_preprocesses_message_iterators(monkeypatch):
    """Materialize FastAPI/Pydantic message iterators before preprocessing."""
    session_id = "preprocessor-iterator-session"
    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache[session_id] = SessionData(session_id=session_id)

    preprocessor = MagicMock(return_value=[])
    monkeypatch.setattr(srv, "_message_preprocessors", [preprocessor])
    create_fn = _create_fn_with_token_aliases()
    messages = iter([{"role": "system", "content": "volatile"}])

    result = await srv._call_client_create(
        create_fn=create_fn,
        request={"messages": messages},
        session_id=session_id,
    )

    assert result == "ok"
    preprocessor.assert_called_once_with([{"role": "system", "content": "volatile"}])
    assert create_fn.await_args.kwargs["messages"] == []


@pytest.mark.asyncio
async def test_call_client_create_tracks_stream_activity_for_all_protocols(monkeypatch):
    session_id = "stream-activity-session"
    session = SessionData(session_id=session_id)
    session.update_last_access = MagicMock(wraps=session.update_last_access)
    srv._session_cache[session_id] = session
    monkeypatch.setattr(srv, "_openai_client", object())

    async def create(*, stream=None, areal_cache=None, **_kwargs):
        async def chunks():
            yield "first"
            yield "second"

        return chunks()

    result = await srv._call_client_create(
        create_fn=create,
        request={},
        session_id=session_id,
        stream=True,
    )

    assert [chunk async for chunk in result] == ["first", "second"]
    assert session.update_last_access.call_count == 2
    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("consume_one", [False, True])
async def test_stream_close_releases_request_lease(monkeypatch, consume_one):
    session_id = f"stream-close-{consume_one}"
    session = SessionData(session_id=session_id)
    srv._session_cache[session_id] = session
    monkeypatch.setattr(srv, "_openai_client", object())

    async def create(*, stream=None, areal_cache=None, **_kwargs):
        async def chunks():
            yield "first"
            yield "second"

        return chunks()

    result = await srv._call_client_create(
        create_fn=create,
        request={},
        session_id=session_id,
        stream=True,
    )
    if consume_one:
        assert await anext(result) == "first"

    await result.aclose()

    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
async def test_unstarted_protocol_stream_close_releases_upstream_lease(monkeypatch):
    session_id = "nested-stream-close"
    session = SessionData(session_id=session_id)
    srv._session_cache[session_id] = session
    monkeypatch.setattr(srv, "_openai_client", object())

    async def create(*, stream=None, areal_cache=None, **_kwargs):
        async def chunks():
            yield "chunk"

        return chunks()

    upstream = await srv._call_client_create(
        create_fn=create,
        request={},
        session_id=session_id,
        stream=True,
    )

    async def protocol_stream():
        async for chunk in upstream:
            yield chunk

    outer = srv._safe_stream_wrapper(protocol_stream(), upstream=upstream)
    await outer.aclose()

    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
async def test_call_client_create_setup_error_does_not_leak_active_request(monkeypatch):
    session_id = "setup-error-session"
    session = SessionData(session_id=session_id)
    srv._session_cache[session_id] = session
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(
        srv.inspect, "signature", MagicMock(side_effect=RuntimeError("bad signature"))
    )

    with pytest.raises(RuntimeError, match="bad signature"):
        await srv._call_client_create(
            create_fn=AsyncMock(),
            request={},
            session_id=session_id,
        )

    assert session.watchdog_status()["active_requests"] == 0


@pytest.mark.asyncio
async def test_responses_injects_max_output_tokens(monkeypatch):
    session_id = "responses-session"
    srv._session_cache[session_id] = SessionData(session_id=session_id)
    create_fn = _create_fn_with_token_aliases()
    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(responses=SimpleNamespace(create=create_fn)),
    )
    monkeypatch.setattr(
        srv,
        "_generation_params",
        {
            "max_completion_tokens": 4096,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 50,
        },
    )

    result = await srv.responses(
        request={
            "input": "hi",
            "max_tokens": 64,
            "max_completion_tokens": 128,
            "max_output_tokens": 256,
        },
        session_id=session_id,
    )

    assert result == "ok"
    assert create_fn.await_args.kwargs["max_output_tokens"] == 4096
    assert "max_tokens" not in create_fn.await_args.kwargs
    assert "max_completion_tokens" not in create_fn.await_args.kwargs


# ---------------------------------------------------------------------------
# Tests: end_session returns interaction_count
# ---------------------------------------------------------------------------


class TestEndSessionInteractionCount:
    @pytest.mark.asyncio
    async def test_end_session_returns_interaction_count(self, monkeypatch):
        """end_session response includes interaction_count field."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            # Start a session.
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            api_key = resp.json()["api_key"]

            # End it immediately (0 interactions).
            resp_end = await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )
            assert resp_end.status_code == 200
            data = resp_end.json()
            assert data["interaction_count"] == 0


# ---------------------------------------------------------------------------
# Tests: export_trajectories (requires session_id + admin auth)
# ---------------------------------------------------------------------------


def _add_response(session, key):
    row = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": key}],
        output_message_list=[{"role": "assistant", "content": "answer"}],
    )
    row.interaction_id = key
    session.completions[key] = row
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_first", [False, True])
async def test_final_reward_retry_keeps_original_response(monkeypatch, finish_first):
    monkeypatch.setattr(srv, "_capacity", 1)
    async with _client() as client:
        start = await client.post(
            "/rl/start_session", headers=_admin_headers(), json={"task_id": "t"}
        )
        sid = start.json()["session_id"]
        headers = {"Authorization": "Bearer " + start.json()["api_key"]}
        session = srv._session_cache[sid]
        _add_response(session, "task")
        payload = {"reward": 1.0, "final_task_reward": True}
        if finish_first:
            await client.post("/rl/end_session", headers=headers)
        else:
            # Simulate a committed write whose acknowledgement was lost.
            first = await client.post("/rl/set_reward", headers=headers, json=payload)
            assert first.status_code == 200
        background = _add_response(session, "background")
        retry = await client.post("/rl/set_reward", headers=headers, json=payload)
        assert retry.status_code == 200
        if not finish_first:
            await client.post("/rl/end_session", headers=headers)
        response = await client.post(
            "/export_trajectories", headers=_admin_headers(), json={"session_id": sid}
        )
        assert response.status_code == 200
        rows = deserialize_interactions(response.json()["interactions"])
        assert list(rows) == ["task"]
        assert rows["task"].reward == 1.0
        assert background.reward is None
        assert session.completions.total_reward == 1.0
        assert sid not in srv._session_cache


def test_final_reward_refreshes_cached_tensor_without_changing_shape():
    session = SessionData("cached")
    row = _add_response(session, "task")
    row._cache = {"rewards": torch.zeros((1, 1), device="cpu")}
    session.set_reward(srv.SetRewardRequest(reward=2.0, final_task_reward=True))
    session.finish()
    rows = session.export_interactions(1.0, "individual")
    restored = deserialize_interactions(srv.serialize_interactions(rows))
    rewards = restored["task"].to_tensor_dict()["rewards"]
    assert rewards.shape == (1, 1)
    assert rewards.item() == 2.0


def test_per_turn_scores_do_not_freeze_session():
    session = SessionData("online")
    for key, reward in [("a", 1.0), ("b", 2.0)]:
        _add_response(session, key)
        session.set_reward(srv.SetRewardRequest(reward=reward))
    session.finish()
    rows = session.export_interactions(1.0, "individual")
    assert [row.reward for row in rows.values()] == [3.0, 2.0]
    with pytest.raises(srv.SessionExportStarted):
        session.export_interactions(1.0, "individual")
    with pytest.raises(srv.SessionExportStarted):
        session.set_reward(srv.SetRewardRequest(reward=5.0))


def test_failed_final_write_cannot_score_later_response():
    session = SessionData("missing")
    with pytest.raises(ValueError):
        session.set_reward(srv.SetRewardRequest(reward=1.0, final_task_reward=True))
    _add_response(session, "late")
    session.finish()
    assert session.export_interactions(1.0, "individual") == {}


def test_late_continuation_rejects_ambiguous_export():
    session = SessionData("ambiguous")
    original = _add_response(session, "a")
    session.set_reward(srv.SetRewardRequest(reward=1.0, final_task_reward=True))
    _add_response(session, "b").parent = original
    session.finish()
    assert session.export_interactions(1.0, "individual") == {}


class TestExportTrajectories:
    """Tests for the export_trajectories endpoint.

    The endpoint requires an explicit ``session_id`` in the request body
    and admin-key authentication.  This eliminates routing ambiguity when
    an API key has been reused across sessions.
    """

    @pytest.mark.asyncio
    async def test_slow_tensor_export_keeps_management_responsive(self, monkeypatch):
        """Exporting long chains must not time out other session endpoints."""
        monkeypatch.setattr(srv, "_capacity", 1)
        started = threading.Event()
        release = threading.Event()
        responsive = []
        original = srv.serialize_interactions

        def serialize(*args, **kwargs):
            started.set()
            responsive.append(release.wait(timeout=2))
            return original(*args, **kwargs)

        monkeypatch.setattr(srv, "serialize_interactions", serialize)
        async with _client() as client:
            response = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "slow-export"},
            )
            session = response.json()
            await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {session['api_key']}"},
                json={},
            )
            export = asyncio.create_task(
                client.post(
                    "/export_trajectories",
                    headers=_admin_headers(),
                    json={"session_id": session["session_id"]},
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 3)
                assert (await client.get("/health")).status_code == 200
            finally:
                release.set()
            assert (await export).status_code == 200
        assert responsive == [True]

    @pytest.mark.asyncio
    async def test_export_with_session_id_and_admin_auth(self, monkeypatch):
        """Export succeeds with required session_id + admin key."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]
            api_key = resp.json()["api_key"]

            # End the session so export doesn't block.
            await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )

            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session_id},
            )
            assert resp_export.status_code == 200
            payload = resp_export.json()
            assert "interactions" in payload
            assert payload["behaviour_metrics"] == {
                "n_turns": 0,
                "generated_tokens": 0,
                "tool_counts": {},
                "invalid_tool_calls": 0,
            }

    @pytest.mark.asyncio
    async def test_group_exports_share_multimodal_tensor_reference(self):
        """Two grouped sessions should export refs and fetch one tensor payload."""
        group_id = "train:task-1"
        pixel_values = torch.arange(12).reshape(1, 3, 2, 2)

        for sample_idx in range(2):
            session_id = f"task-1:{sample_idx}-0"
            session = SessionData(
                session_id=session_id,
                processor_cache_group_id=group_id,
            )
            interaction = InteractionWithTokenLogpReward()
            interaction.interaction_id = f"interaction-{sample_idx}"
            interaction.messages = [{"role": "user", "content": "question"}]
            interaction.output_message_list = [
                {"role": "assistant", "content": "answer"}
            ]
            interaction.reward = 1.0
            interaction._cache = {
                "input_ids": torch.tensor([[sample_idx, 2]]),
                "multi_modal_input": [{"pixel_values": pixel_values}],
            }
            session.completions[interaction.interaction_id] = interaction
            session.finish()
            srv._session_cache[session_id] = session

        async with _client() as client:
            responses = []
            for sample_idx in range(2):
                response = await client.post(
                    "/export_trajectories",
                    headers=_admin_headers(),
                    json={
                        "session_id": f"task-1:{sample_idx}-0",
                        "supports_shared_tensor_references": True,
                    },
                )
                assert response.status_code == 200
                responses.append(response.json())

            first_item = next(
                iter(responses[0]["interactions"]["interactions"].values())
            )
            second_item = next(
                iter(responses[1]["interactions"]["interactions"].values())
            )
            first_ref = first_item["multi_modal_input"][0]["pixel_values"]
            second_ref = second_item["multi_modal_input"][0]["pixel_values"]
            assert first_ref == second_ref
            assert responses[0]["tensor_reference_group_id"] == group_id
            assert "data" not in first_ref

            fetch_response = await client.post(
                "/rl/fetch_shared_tensors",
                headers=_admin_headers(),
                json={"group_id": group_id, "ref_ids": [first_ref["ref_id"]]},
            )

        assert fetch_response.status_code == 200
        fetched = deserialize_value(fetch_response.json()["tensors"])
        assert list(fetched) == [first_ref["ref_id"]]
        torch.testing.assert_close(
            fetched[first_ref["ref_id"]], pixel_values, rtol=0, atol=0
        )
        resolver = SharedTensorResolver()
        fetches = []

        async def fetch(ref_ids):
            fetches.append(ref_ids)
            return fetched

        restored = [
            deserialize_interactions(
                await resolver.resolve(
                    response["interactions"], group_id=group_id, fetch=fetch
                )
            )
            for response in responses
        ]
        images = [
            next(iter(items.values())).to_tensor_dict()["multi_modal_input"][0][
                "pixel_values"
            ]
            for items in restored
        ]
        assert images[0] is images[1]
        assert len(fetches) == 1

    @pytest.mark.asyncio
    async def test_group_export_without_reference_capability_keeps_inline_tensor(self):
        """Legacy clients should continue receiving inline multimodal tensors."""
        pixel_values = torch.arange(4)
        session = SessionData(
            session_id="legacy-session",
            processor_cache_group_id="train:legacy-task",
        )
        interaction = InteractionWithTokenLogpReward()
        interaction.interaction_id = "legacy-interaction"
        interaction.messages = [{"role": "user", "content": "question"}]
        interaction.output_message_list = [{"role": "assistant", "content": "answer"}]
        interaction.reward = 1.0
        interaction._cache = {
            "input_ids": torch.tensor([[1, 2]]),
            "multi_modal_input": [{"pixel_values": pixel_values}],
        }
        session.completions[interaction.interaction_id] = interaction
        session.finish()
        srv._session_cache[session.session_id] = session

        async with _client() as client:
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session.session_id},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["interactions"]["__format__"] == "mm-blobs-v1"
        serialized_image = next(iter(data["interactions"]["blobs"].values()))
        assert serialized_image["type"] == "tensor"
        assert serialized_image["data"] is not None
        assert data["tensor_reference_group_id"] is None
        restored = deserialize_interactions(data["interactions"])
        torch.testing.assert_close(
            restored["legacy-interaction"].to_tensor_dict()["multi_modal_input"][0][
                "pixel_values"
            ],
            pixel_values,
            rtol=0,
            atol=0,
        )

    @pytest.mark.asyncio
    async def test_export_rejects_non_admin_key(self, monkeypatch):
        """Export requires admin auth; a session key must be rejected."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]
            api_key = resp.json()["api_key"]

            await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )

            resp_export = await client.post(
                "/export_trajectories",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"session_id": session_id},
            )
            assert resp_export.status_code == 403

    @pytest.mark.asyncio
    async def test_export_rejects_missing_session_id(self, monkeypatch):
        """Omitting session_id from body triggers a validation error (422)."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={},
            )
            assert resp_export.status_code == 422

    @pytest.mark.asyncio
    async def test_export_survives_key_remap(self, monkeypatch):
        """Explicit session_id resolves correctly even after key remapping.

        After a session refresh the API key maps to the NEW session.
        Because export uses the explicit session_id, it still targets
        the OLD (completed) session without blocking.
        """
        monkeypatch.setattr(srv, "_capacity", 2)
        async with _client() as client:
            # Start first session with a specific key.
            resp1 = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "task-0", "api_key": "shared-key"},
            )
            assert resp1.status_code == 200
            session_id_old = resp1.json()["session_id"]

            # End the first session.
            await client.post(
                "/rl/end_session",
                headers={"Authorization": "Bearer shared-key"},
                json={},
            )

            # Start a second session reusing the same key.
            resp2 = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "task-1", "api_key": "shared-key"},
            )
            assert resp2.status_code == 200
            session_id_new = resp2.json()["session_id"]
            assert session_id_new != session_id_old

            # API key now points to the NEW session.
            assert srv._api_key_to_session["shared-key"] == session_id_new

            # Export the OLD session by session_id — unaffected by the remap.
            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session_id_old},
            )
            assert resp_export.status_code == 200
            assert "interactions" in resp_export.json()
