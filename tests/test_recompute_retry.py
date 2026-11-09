# SPDX-License-Identifier: Apache-2.0

import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.core.global_hydra import GlobalHydra

from areal.api.cli_args import PPOActorConfig, parse_cli_args, to_structured_cfg
from areal.trainer.ppo.actor import PPOActor


def _batch():
    return [
        {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.bool),
            "loss_mask": torch.tensor([[False, True, True]]),
        },
        {
            "input_ids": torch.tensor([[4, 5]], dtype=torch.long),
            "attention_mask": torch.ones((1, 2), dtype=torch.bool),
            "loss_mask": torch.tensor([[False, True]]),
        },
    ]


def _actor(**config_kwargs):
    config = PPOActorConfig(
        experiment_name="retry-test",
        trial_name="trial",
        backend="fsdp:d1",
        **config_kwargs,
    )
    engine = SimpleNamespace(
        eval=MagicMock(),
        forward=MagicMock(),
        get_version=lambda: 7,
    )
    return PPOActor(config, engine)


@pytest.mark.parametrize("value", [-1, 1.5, "abc", "", True])
def test_retry_invalid_budget_rejected(value):
    """Reject an invalid budget before any scoring pass."""
    with pytest.raises(ValueError, match="recompute_max_retries.*non-negative integer"):
        _actor(recompute_max_retries=value)


@pytest.mark.parametrize("budget", [0, 2])
@pytest.mark.parametrize("source", ["yaml", "cli"])
def test_retry_config_parsing_controls_attempts(tmp_path, budget, source):
    """Exercise the real YAML/CLI parser and apply its budget to scoring."""
    path = tmp_path / "retry.yaml"
    path.write_text(
        "actor: {}\n"
        if source == "cli"
        else f"actor:\n  recompute_max_retries: {budget}\n"
    )
    argv = ["--config", str(path)]
    if source == "cli":
        argv.append(f"++actor.recompute_max_retries={budget}")
    try:
        parsed, _ = parse_cli_args(argv)
        structured = to_structured_cfg(parsed.actor, PPOActorConfig)
        actor = _actor(recompute_max_retries=structured.recompute_max_retries)
    finally:
        GlobalHydra.instance().clear()
    assert actor.config.recompute_max_retries == budget
    actor.engine.forward.return_value = torch.full((2, 3), float("nan"))
    if budget:
        with pytest.raises(RuntimeError, match=f"after {budget + 1} attempts"):
            actor.compute_logp(_batch())
    else:
        actor.compute_logp(_batch())
    assert actor.engine.forward.call_count == budget + 1


def test_retry_disabled_preserves_original_behavior():
    """Explicitly disabling retries preserves the previous scoring behavior."""
    actor = _actor(recompute_max_retries=0)
    actor.engine.forward.return_value = torch.full((2, 3), float("nan"))
    actor._recompute_has_nonfinite = MagicMock(
        side_effect=AssertionError("extra check")
    )

    result = actor.compute_logp(_batch())

    assert actor.engine.forward.call_count == 1
    assert torch.isnan(result[0]).all()
    actor._recompute_has_nonfinite.assert_not_called()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_retry_transient_nonfinite_preserves_input_and_weights(bad):
    """Retry a completed bad forward on the same batch without computing gradients."""
    actor = _actor()
    assert actor.config.recompute_max_retries == 1
    weight = torch.nn.Parameter(torch.tensor(-0.5))
    inputs = []

    def forward(*, input_, aggregate_fn):
        assert not torch.is_grad_enabled()
        inputs.append(input_["input_ids"].clone())
        scores = weight.expand(2, 3).clone()
        if len(inputs) == 1:
            scores[0, 0] = bad
        return scores

    actor.engine.forward.side_effect = forward
    result = actor.compute_logp(_batch())

    assert actor.engine.forward.call_count == actor.engine.eval.call_count == 2
    torch.testing.assert_close(inputs[0], inputs[1], rtol=0, atol=0)
    torch.testing.assert_close(weight, torch.tensor(-0.5), rtol=0, atol=0)
    assert weight.grad is None
    for output, length in zip(result, [3, 2], strict=True):
        torch.testing.assert_close(
            output, torch.full((1, length), -0.5), rtol=0, atol=0
        )
        assert not output.requires_grad


def test_retry_finite_result_runs_once():
    """Enabling retries does not repeat a healthy scoring pass."""
    actor = _actor()
    actor.engine.forward.return_value = torch.zeros((2, 3))

    actor.compute_logp(_batch())

    assert actor.engine.forward.call_count == 1


@pytest.mark.parametrize("budget", [1, 2])
def test_retry_persistent_nonfinite_exhausts_budget(budget):
    """Stop after the requested extra attempts instead of returning bad scores."""
    actor = _actor(recompute_max_retries=budget)
    actor.engine.forward.return_value = torch.full((2, 3), float("nan"))

    with pytest.raises(RuntimeError, match=f"after {budget + 1} attempts"):
        actor.compute_logp(_batch())

    assert actor.engine.forward.call_count == budget + 1


def test_retry_forward_exception_propagates_without_retry():
    """Do not treat device or model exceptions as retriable output corruption."""
    actor = _actor()
    failure = RuntimeError("device failure")
    actor.engine.forward.side_effect = failure

    with pytest.raises(RuntimeError, match="device failure") as caught:
        actor.compute_logp(_batch())

    assert caught.value is failure
    assert actor.engine.forward.call_count == 1


def _distributed_retry_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=30),
    )
    group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=30))
    try:
        for persistent in (False, True):
            actor = _actor()
            actor.engine.cpu_group = group
            calls = 0

            def forward(*, input_, aggregate_fn):
                nonlocal calls
                calls += 1
                scores = torch.zeros((2, 3))
                if rank == 1 and (persistent or calls == 1):
                    scores[0, 1] = float("nan")
                return scores

            actor.engine.forward.side_effect = forward
            with patch("areal.trainer.ppo.actor.logger") as log:
                if persistent:
                    with pytest.raises(RuntimeError, match="after 2 attempts"):
                        actor.compute_logp(_batch())
                    log.error.assert_called_once()
                else:
                    outputs = actor.compute_logp(_batch())
                    assert all(torch.isfinite(x).all() for x in outputs)
                    log.error.assert_not_called()
            detections = [
                call.args[0] % call.args[1:]
                for call in log.warning.call_args_list
                if "detected" in call.args[0]
            ]
            if rank == 0:
                assert detections == []
            else:
                assert len(detections) == (2 if persistent else 1)
                for attempt, message in enumerate(detections, start=1):
                    assert "rank=1, model_version=7" in message
                    assert f"attempt={attempt}/2" in message
            # Rank zero must repeat its healthy pass when rank one fails.
            assert calls == 2
    finally:
        dist.destroy_process_group(group)
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
def test_retry_rank_local_failure_retries_or_stops_all_ranks(
    monkeypatch, tmp_path, ip_stack
):
    """Real CPU collectives keep healthy and failing workers on the same attempt."""
    if not dist.is_gloo_available() or not ip_stack["ipv4_loopback"]:
        pytest.skip("Gloo and local sockets are required")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    processes = mp.spawn(
        _distributed_retry_worker,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=2,
        join=False,
    )
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if processes.join(timeout=1):
                return
        pytest.fail("Retry workers did not finish within 90 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
