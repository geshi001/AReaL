# SPDX-License-Identifier: Apache-2.0

"""Pause/resume must reach proxy workers, not just rollout workers.

Proxy workers run their own ``RemoteInfEngine`` against the same inference
servers. If they are not paused, they keep issuing generation requests during
the weight-update window while ``pause_generation`` clears those servers'
caches — tokens get attributed to the wrong weight version, and VLM rollouts
crash outright on a stale multimodal cache reference.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from areal.api.cli_args import AgentConfig, InferenceEngineConfig
from areal.infra.controller.rollout_controller import RolloutController


class _RecordingController:
    """Minimal stand-in exercising only the pause/resume branch logic."""

    def __init__(self, proxy_started: bool):
        self.calls: list[str] = []
        self._proxy_started = proxy_started

        class _Dispatcher:
            def __init__(self, calls):
                self._calls = calls

            def pause(self):
                self._calls.append("dispatcher.pause")

            def resume(self):
                self._calls.append("dispatcher.resume")

        self.dispatcher = _Dispatcher(self.calls)

    def _collective_rpc(self, method, *args, **kwargs):
        self.calls.append(f"workers.{method}")

    def _proxy_collective_rpc(self, method, *args, **kwargs):
        self.calls.append(f"proxy.{method}")

    pause = RolloutController.pause
    resume = RolloutController.resume


def test_pause_reaches_proxy_workers_when_started():
    """Test that pause is broadcast to proxy workers once the proxy is up.

    Proxy workers are paused before rollout workers so the fewest requests are
    still in flight when ``pause_generation`` later aborts and clears caches.
    """
    controller = _RecordingController(proxy_started=True)

    controller.pause()

    assert controller.calls == [
        "dispatcher.pause",
        "proxy.pause",
        "workers.pause",
    ]


def test_resume_reaches_proxy_workers_when_started():
    """Test that resume is broadcast to proxy workers before dispatching resumes."""
    controller = _RecordingController(proxy_started=True)

    controller.resume()

    # Proxy engines must be un-paused before the dispatcher starts handing out
    # new episodes, otherwise the first requests stall on the pause gate.
    assert controller.calls == [
        "workers.resume",
        "proxy.resume",
        "dispatcher.resume",
    ]


def test_pause_skips_proxy_rpc_without_proxy_workers():
    """Test that plain RolloutWorkflow runs issue no proxy RPC."""
    controller = _RecordingController(proxy_started=False)

    controller.pause()
    controller.resume()

    assert controller.calls == [
        "dispatcher.pause",
        "workers.pause",
        "workers.resume",
        "dispatcher.resume",
    ]
    assert not any(call.startswith("proxy.") for call in controller.calls)


def test_proxy_partial_startup_cleans_all_created_roles():
    """Failed startup must not leak earlier CPU forks or the failing role."""
    config = InferenceEngineConfig(
        backend="vllm:d1",
        agent=AgentConfig(agent_cls_path="test.Agent", proxy_replicas_per_worker=3),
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
    controller = RolloutController(Mock(), config, scheduler)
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
