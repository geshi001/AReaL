from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from tests.test_megatron_bridge_config import _load_function

from areal.api.cli_args import (
    MicroBatchSpec,
    NormConfig,
    PPOActorConfig,
    RejectionSamplingConfig,
)
from areal.engine.core.train_engine import compute_total_loss_weight
from areal.trainer.ppo import actor as actor_module
from areal.trainer.ppo.actor import (
    PPOActor,
    _resolve_proximal_logp,
    _sequence_logprob_error_mask,
    grpo_loss_fn,
)
from areal.trainer.ppo.loss_reduction import prepare_policy_gradient_batch
from areal.utils import stats_tracker
from areal.utils.data import MicroBatchList, Normalization
from areal.utils.functional import ppo_actor_loss_fn
from areal.utils.stats_tracker import DistributedStatsTracker


@pytest.fixture
def fake_dp_group():
    dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _rollout_batch(logp_differences: torch.Tensor) -> dict[str, torch.Tensor]:
    n_rows = logp_differences.shape[0]
    recomputed = torch.full((n_rows, 6), -1.0, dtype=torch.float32)
    generation = recomputed.clone()
    generation[:, 1:4] -= logp_differences
    # Prompt/padding logprobs must not affect the error metric.
    generation[:, [0, 4, 5]] = -1000.0
    return {
        "input_ids": torch.zeros((n_rows, 6), dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]]).expand(n_rows, -1),
        "loss_mask": torch.tensor([[0, 0, 1, 1, 1, 0]]).expand(n_rows, -1).clone(),
        "logprobs": torch.roll(generation, shifts=1, dims=-1),
        "prox_logp": recomputed,
        "rewards": torch.tensor([1.0] + [0.0] * (n_rows - 1)),
    }


@pytest.mark.parametrize("decoupled", [True, False])
def test_sequence_error_masks_whole_rows_using_generation_logprobs(decoupled):
    """Absolute logp errors cannot cancel, even if standard PPO overwrites logprobs."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=decoupled,
        recompute_logprob=True,
        seq_logprob_error_threshold=2.0,
        kl_ctl=0.0,
    )
    actor = PPOActor(config, MagicMock())
    differences = torch.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [-2.0, -2.0, -2.0]])
    data = _rollout_batch(differences)
    expected_mask = torch.tensor(
        [[0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        dtype=torch.float32,
    )

    result = actor.compute_advantages([data])[0]

    torch.testing.assert_close(result["loss_mask"], expected_mask, rtol=0, atol=0)
    assert torch.isfinite(result["advantages"]).all()


def test_sequence_error_keeps_equal_threshold_and_empty_rows():
    """Equality is in bounds, and rows with no generated tokens remain masked."""
    config = PPOActorConfig(
        backend="fsdp:d1", seq_logprob_error_threshold=2.0, kl_ctl=0.0
    )
    data = _rollout_batch(torch.full((2, 3), torch.log(torch.tensor(2.0))))
    data["loss_mask"][1].zero_()
    expected_mask = torch.roll(data["loss_mask"].float(), -1, -1)

    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]

    torch.testing.assert_close(result["loss_mask"], expected_mask, rtol=0, atol=0)


def test_sequence_error_preserves_rewards_in_leave_one_out_baseline():
    """A masked winner still participates in its peers' reward statistics."""
    norm = NormConfig(
        mean_level="group",
        mean_leave1out=True,
        std_level="group",
        std_leave1out=True,
        group_size=4,
        eps=1e-6,
    )
    config = PPOActorConfig(
        backend="fsdp:d1",
        seq_logprob_error_threshold=2.0,
        reward_norm=norm,
        kl_ctl=0.0,
    )
    data = _rollout_batch(torch.tensor([[2.0] * 3] + [[0.0] * 3] * 3))
    expected_reward = Normalization(norm)(data["rewards"].clone())

    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]

    torch.testing.assert_close(result["loss_mask"][0], torch.zeros(6), rtol=0, atol=0)
    torch.testing.assert_close(
        result["advantages"][1:, 1:4],
        expected_reward[1:, None].expand(-1, 3),
        rtol=1e-6,
        atol=1e-6,
    )


def test_sequence_error_with_reuse_keeps_ratio_one_and_correction_gradient():
    """The extra filtering forward does not replace reused proximal logprobs."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=True,
        prox_logp_method="reuse",
        ppo_n_minibatches=1,
        seq_logprob_error_threshold=2.0,
        kl_ctl=0.0,
        rejection_sampling=RejectionSamplingConfig(upper=5.0),
    )
    data = _rollout_batch(torch.zeros((1, 3)))
    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]
    logprobs = torch.full((1, 6), -2.0, requires_grad=True)
    proximal = _resolve_proximal_logp(
        prox_logp_gt=result["prox_logp"],
        prox_logp_method=config.prox_logp_method,
        old_logp=result["logprobs"],
        logprobs=logprobs,
        versions=None,
        current_version=None,
    )
    mask = result["loss_mask"].bool()
    loss, stat = ppo_actor_loss_fn(
        logprobs=logprobs,
        proximal_logprobs=proximal,
        old_logprobs=result["logprobs"],
        advantages=result["advantages"],
        eps_clip=config.eps_clip,
        loss_mask=mask,
        rejection_sampling=config.rejection_sampling,
    )
    loss.backward()

    torch.testing.assert_close(
        stat["importance_weight"][mask], torch.ones(3), rtol=0, atol=0
    )
    correction = torch.exp(logprobs.detach() - result["logprobs"])
    torch.testing.assert_close(
        logprobs.grad[mask], -correction[mask] / 3, rtol=0, atol=0
    )


@pytest.mark.parametrize("method", ["reuse", "recompute", "loglinear", "metrics"])
def test_sequence_error_requires_recomputation_for_every_proximal_method(method):
    """Other backends retain the original independent error-filter forward."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=True,
        prox_logp_method=method,
        ppo_n_minibatches=1,
        seq_logprob_error_threshold=2.0,
    )
    assert config.should_compute_prox_logp()


def _reuse_error_config(**overrides):
    values = dict(
        backend="megatron:d1p1t1",
        use_decoupled_loss=True,
        prox_logp_method="reuse",
        loss_aggregation="token-mean",
        disable_dropout=True,
        ppo_n_minibatches=1,
        seq_logprob_error_threshold=2.0,
        kl_ctl=0.0,
    )
    values.update(overrides)
    return PPOActorConfig(**values)


@pytest.mark.parametrize("mtp", [False, True])
def test_megatron_reuse_error_filter_skips_independent_forward(mtp):
    """A training-forward gate needs no prox_logp tensor or inference call."""
    config = _reuse_error_config()
    config.megatron.enable_mtp_training = mtp
    batch = _rollout_batch(torch.zeros(2, 3))
    batch.pop("prox_logp")
    actor = PPOActor(config, MagicMock())

    result = actor.compute_advantages([batch])[0]

    assert config.uses_training_logprob_filter()
    assert not config.should_compute_prox_logp()
    assert "prox_logp" not in result
    actor.engine.forward.assert_not_called()
    torch.testing.assert_close(
        result["loss_mask"].sum(), torch.tensor(6.0), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "change",
    [
        "backend",
        "mode",
        "method",
        "kl",
        "adv",
        "aux",
        "z_loss",
        "tree",
        "dropout",
    ],
)
def test_unsupported_error_filter_config_retains_recompute(change):
    """Configurations needing prefiltered statistics/auxiliary masks fall back."""
    config = _reuse_error_config()
    if change == "backend":
        config.backend = "fsdp:d1"
    elif change == "mode":
        config.loss_aggregation = "prompt-mean"
    elif change == "method":
        config.prox_logp_method = "recompute"
    elif change == "kl":
        config.kl_ctl = 0.1
    elif change == "adv":
        config.adv_norm = NormConfig()
    elif change == "aux":
        config.mindspeed.moe_aux_loss_coeff = 0.01
    elif change == "z_loss":
        config.megatron.moe_z_loss_coeff = 0.01
    elif change == "tree":
        config.enable_tree_training = True
    else:
        config.disable_dropout = False
    assert not config.uses_training_logprob_filter()
    assert config.should_compute_prox_logp()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("filter_all", [False, True])
def test_training_forward_filter_matches_precomputed_loss_and_gradient(
    packed, filter_all, monkeypatch
):
    """Match the old gate, LOO, RS denominator and token IS on the same policy."""
    # This test compares numerical objectives, not tracker state across layouts.
    for method in ("denominator", "stat", "stat_compact"):
        monkeypatch.setattr(stats_tracker, method, MagicMock())
    differences = (
        torch.full((4, 3), 2.0)
        if filter_all
        else torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.2, -0.2, 0.0], [0.01, 0.01, 0.01]]
        )
    )
    norm = NormConfig(
        mean_level="group",
        mean_leave1out=True,
        std_level="group",
        std_leave1out=True,
        group_size=4,
        eps=1e-6,
    )
    source = _rollout_batch(differences)
    logp = source["prox_logp"].clone()
    reference_config = _reuse_error_config(backend="fsdp:d1", reward_norm=norm)
    deferred_config = _reuse_error_config(reward_norm=norm)
    reference = PPOActor(reference_config, MagicMock()).compute_advantages(
        [{key: value.clone() for key, value in source.items()}]
    )[0]
    deferred = PPOActor(deferred_config, MagicMock()).compute_advantages(
        [{key: value.clone() for key, value in source.items() if key != "prox_logp"}]
    )[0]
    if packed:
        for batch in (reference, deferred):
            for key, value in list(batch.items()):
                if torch.is_tensor(value) and value.ndim == 2:
                    batch[key] = value.flatten()
            batch["cu_seqlens"] = torch.arange(5, dtype=torch.int32) * 6
        logp = logp.flatten()
    rs = RejectionSamplingConfig(
        level="sequence", action="mask", metric="ratio", lower=0.999, upper=1.002
    )
    importance = RejectionSamplingConfig(
        level="token", action="clamp", metric="ratio", upper=1e30
    )
    common = dict(
        eps_clip=0.2,
        eps_clip_higher=0.28,
        c_clip=None,
        use_decoupled_loss=True,
        prox_logp_method="reuse",
        rejection_sampling=rs,
        importance_sampling=importance,
    )
    reference_logp = logp.clone().requires_grad_()
    deferred_logp = logp.clone().requires_grad_()
    reference_loss = grpo_loss_fn(
        reference_logp, torch.zeros_like(logp), reference, **common
    )
    metric_mask = deferred["loss_mask"].bool().clone()
    log_train_inference_stats = MagicMock()
    monkeypatch.setattr(
        actor_module, "log_train_inference_stats", log_train_inference_stats
    )
    deferred_loss, count = grpo_loss_fn(
        deferred_logp,
        torch.zeros_like(logp),
        deferred,
        seq_logprob_error_threshold=2.0,
        **common,
    )
    torch.testing.assert_close(
        log_train_inference_stats.call_args.args[2], metric_mask, rtol=0, atol=0
    )
    torch.testing.assert_close(deferred_loss, reference_loss, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        count, reference["loss_mask"].count_nonzero(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.autograd.grad(deferred_loss, deferred_logp)[0],
        torch.autograd.grad(reference_loss, reference_logp)[0],
        rtol=1e-6,
        atol=1e-7,
    )
    # The RS-rejected fourth row remains in this count; the error-rejected second does not.
    assert count == (0 if filter_all else 9)


def test_packed_error_filter_matches_row_gate_at_threshold_and_empty_row():
    """Packing keeps row boundaries, an inclusive threshold and original holes."""
    batch = _rollout_batch(torch.full((3, 3), torch.log(torch.tensor(2.0))))
    mask = torch.roll(batch["loss_mask"], -1, -1).bool()
    mask[-1] = False
    behavior = torch.roll(batch["logprobs"], -1, -1)
    actual = _sequence_logprob_error_mask(
        batch["prox_logp"].flatten(),
        behavior.flatten(),
        mask.flatten(),
        2.0,
        torch.arange(4, dtype=torch.int32) * 6,
    )
    torch.testing.assert_close(actual.reshape_as(mask), mask, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["recompute", "loglinear", "metrics"])
def test_nonreuse_minibatches_share_one_prefilter_forward(
    method, fake_dp_group, monkeypatch
):
    """The trainer computes one fixed gate before four optimizer minibatches."""
    monkeypatch.setattr(
        "areal.utils.data.current_platform",
        SimpleNamespace(device_type="cpu", current_device=lambda: torch.device("cpu")),
    )
    tracker = DistributedStatsTracker()
    for name in (
        "denominator",
        "stat",
        "stat_compact",
        "scalar",
        "scope",
        "disable_scope",
    ):
        monkeypatch.setattr(stats_tracker, name, getattr(tracker, name))
    config = _reuse_error_config(prox_logp_method=method, ppo_n_minibatches=4)
    batch = _rollout_batch(torch.tensor([[0.0] * 3, [2.0] * 3] * 4))
    recomputed = batch.pop("prox_logp")
    engine = MagicMock()
    engine.forward.return_value = recomputed
    engine.data_parallel_group = fake_dp_group
    engine.device = "cpu"
    engine.get_version.return_value = 0
    actor = PPOActor(config, engine)
    observed = []

    def train_batch(data, loss_fn, loss_weight_fn):
        assert loss_fn.keywords["seq_logprob_error_threshold"] is None
        observed.append(data)
        return {}

    engine.train_batch.side_effect = train_batch
    controller = MagicMock()
    controller.compute_logp.side_effect = actor.compute_logp
    controller.compute_advantages.side_effect = actor.compute_advantages
    controller.ppo_update.side_effect = actor.ppo_update
    controller.prepare_batch.return_value = [batch]
    trainer = MagicMock()
    trainer.config = SimpleNamespace(
        actor=config,
        total_train_epochs=1,
        total_train_steps=None,
        memory_profiler=None,
        dynamic_bs=False,
        gconfig=SimpleNamespace(n_samples=4),
    )
    trainer.actor = controller
    trainer.recover_info = trainer.critic = trainer.ref = None
    trainer.teachers = []
    trainer.train_dataloader = [None]
    trainer._requires_proxy_workflow.return_value = False
    trainer._pd_weight_update_metas = []
    trainer.weight_update_meta.with_version.return_value.colocate_mode = False
    for role in ("actor", "critic", "ref", "teacher", "rollout"):
        setattr(trainer, f"_should_offload_{role}", False)
    no_scope = SimpleNamespace(
        record_timing=lambda *args: nullcontext(),
        trace_scope=lambda *args, **kwargs: nullcontext(),
    )
    train = _load_function(
        "areal/trainer/rl_trainer.py",
        "train",
        {
            "stats_tracker": no_scope,
            "perf_tracer": no_scope,
            "Category": MagicMock(),
            "is_single_controller": lambda: False,
        },
    )

    train(trainer, workflow=object())

    assert config.should_compute_prox_logp()
    controller.compute_logp.assert_called_once()
    engine.forward.assert_called_once()
    assert len(observed) == 4
    masks = torch.cat([data["loss_mask"] for data in observed])
    assert sorted(masks.sum(-1).tolist()) == [0.0] * 4 + [3.0] * 4
    # Filtering occurs once against the pre-update policy, not each updated minibatch.
    assert all(data.get("prox_logp") is not None for data in observed) == (
        method != "loglinear"
    )


def test_sequence_error_preserves_loglinear_proximal_approximation():
    """The filtering-only forward must not override loglinear's approximation."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=True,
        prox_logp_method="loglinear",
        seq_logprob_error_threshold=2.0,
        kl_ctl=0.0,
    )
    data = _rollout_batch(torch.zeros((1, 3)))
    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]
    training_logprobs = torch.full((1, 6), -3.0)

    proximal = _resolve_proximal_logp(
        prox_logp_gt=result["prox_logp"],
        prox_logp_method=config.prox_logp_method,
        old_logp=result["logprobs"],
        logprobs=training_logprobs,
        versions=torch.zeros((1, 6), dtype=torch.long),
        current_version=2,
    )

    torch.testing.assert_close(
        proximal[result["loss_mask"].bool()], torch.full((3,), -2.0), rtol=0, atol=0
    )


@pytest.mark.parametrize("filter_all", [True, False])
@pytest.mark.parametrize(
    "mode", ["token-mean", "seq-mean", "traj-mean", "prompt-mean", "constant"]
)
def test_sequence_error_all_filtered_batch_has_safe_global_normalization(
    filter_all, mode, fake_dp_group
):
    """A single-rank fully filtered batch normalizes safely with zero gradient."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=True,
        prox_logp_method="reuse",
        ppo_n_minibatches=1,
        seq_logprob_error_threshold=2.0,
        kl_ctl=0.0,
        loss_aggregation=mode,
        loss_aggregation_divisor=3.0 if mode == "constant" else None,
    )
    difference = 2.0 if filter_all else 0.0
    data = _rollout_batch(torch.full((1, 3), difference))
    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]
    prepared = prepare_policy_gradient_batch(
        result,
        mode=mode,
        divisor=config.loss_aggregation_divisor,
        group_sizes=[1] if mode in ("traj-mean", "prompt-mean") else None,
    )
    reduction = prepared.for_steps([result], dp_group=fake_dp_group, device="cpu")[0]
    mb_list = MicroBatchList(
        data=result, mb_spec=MicroBatchSpec(n_mbs=1), mbs=[result], group_lens=[1]
    )
    total_weight = compute_total_loss_weight(
        mb_list, reduction.normalizer_fn, fake_dp_group
    )
    logprobs = result["logprobs"].clone().requires_grad_(True)
    loss, _ = ppo_actor_loss_fn(
        logprobs=logprobs,
        proximal_logprobs=logprobs.detach(),
        old_logprobs=result["logprobs"],
        advantages=result["advantages"],
        eps_clip=config.eps_clip,
        loss_mask=result["loss_mask"].bool(),
        pg_reduction=reduction,
        unit_weights=result.get("unit_weights"),
    )
    scaled_loss = loss * reduction.normalizer_fn(result) / total_weight
    scaled_loss.backward()

    expected_weight = 1.0 if filter_all or mode != "token-mean" else 3.0
    torch.testing.assert_close(
        total_weight, torch.tensor(expected_weight), rtol=0, atol=0
    )
    if filter_all:
        torch.testing.assert_close(logprobs.grad, torch.zeros((1, 6)), rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            logprobs.grad[result["loss_mask"].bool()],
            torch.full((3,), -1 / 3),
            rtol=0,
            atol=0,
        )


def test_safe_global_normalization_preserves_positive_fractional_weights(fake_dp_group):
    """Only a zero total gets a fallback; positive engine weights are unchanged."""
    mb_list = MicroBatchList(
        data={}, mb_spec=MicroBatchSpec(n_mbs=1), mbs=[{}], group_lens=[1]
    )
    total_weight = compute_total_loss_weight(
        mb_list, lambda _: torch.tensor(0.25), fake_dp_group
    )

    torch.testing.assert_close(total_weight, torch.tensor(0.25), rtol=0, atol=0)


@pytest.mark.parametrize("filter_all", [False, True])
def test_sequence_error_batch_advantage_norm_joins_remote_collectives(
    monkeypatch, filter_all
):
    """Active and fully masked shards follow the same batch-normalization collectives."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        seq_logprob_error_threshold=2.0,
        adv_norm=NormConfig(),
        kl_ctl=0.0,
    )
    actor = PPOActor(config, MagicMock())
    data = _rollout_batch(torch.full((1, 3), 2.0 if filter_all else 0.0))
    remote = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    global_mean = remote.sum() / 3 if filter_all else (remote.sum() + 3) / 6
    remote_addends = [
        torch.tensor(3.0),
        remote.sum(),
        torch.tensor(3.0),
        (remote - global_mean).square().sum(),
    ]
    addends = iter(remote_addends)
    calls = []

    def all_reduce(tensor, op, group):
        calls.append((op, group))
        if op == dist.ReduceOp.MAX:
            tensor.fill_(1)
        else:
            tensor.add_(next(addends).reshape_as(tensor))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)

    result = actor.compute_advantages([data])[0]

    group = actor.engine.data_parallel_group
    assert calls == [(dist.ReduceOp.MAX, group)] + [(dist.ReduceOp.SUM, group)] * 4
    if filter_all:
        torch.testing.assert_close(
            result["advantages"], torch.zeros((1, 6)), rtol=0, atol=0
        )
    else:
        global_values = torch.cat([torch.ones(3, dtype=torch.float64), remote])
        expected = (1 - global_mean) / (global_values.std() + config.adv_norm.eps)
        torch.testing.assert_close(
            result["advantages"][result["loss_mask"].bool()],
            expected.float().expand(3),
            rtol=1e-6,
            atol=1e-6,
        )


def test_sequence_error_preserves_prompt_length_statistics(monkeypatch):
    """Filtering changes loss eligibility, not the recorded prompt token count."""
    config = PPOActorConfig(
        backend="fsdp:d1", seq_logprob_error_threshold=2.0, kl_ctl=0.0
    )
    actor = PPOActor(config, MagicMock())
    data = _rollout_batch(torch.tensor([[0.0] * 3, [2.0] * 3]))
    result = actor.compute_advantages([data])[0]
    tracker = MagicMock()
    monkeypatch.setattr(actor_module, "stats_tracker", tracker)
    monkeypatch.setattr(
        actor_module,
        "split_training_batch_into_microbatches",
        lambda data, **kwargs: SimpleNamespace(mbs=[data]),
    )

    actor._ppo_update(result)

    recorded = next(
        call.kwargs["prompt_len"]
        for call in tracker.stat.call_args_list
        if "prompt_len" in call.kwargs
    )
    torch.testing.assert_close(recorded, torch.tensor([2.0, 2.0]), rtol=0, atol=0)


def test_disabled_sequence_error_preserves_loss_mask_without_recomputation():
    """Default configuration does not require or inspect recomputed logprobs."""
    config = PPOActorConfig(backend="fsdp:d1", kl_ctl=0.0)
    data = _rollout_batch(torch.full((1, 3), 2.0))
    data.pop("prox_logp")
    expected_mask = torch.roll(data["loss_mask"].float(), -1, -1)

    result = PPOActor(config, MagicMock()).compute_advantages([data])[0]

    assert not config.should_compute_prox_logp()
    torch.testing.assert_close(result["loss_mask"], expected_mask, rtol=0, atol=0)


def test_sequence_error_without_recomputed_logprobs_raises():
    """A missing filtering forward must not silently use rollout logprobs."""
    config = PPOActorConfig(backend="fsdp:d1", seq_logprob_error_threshold=2.0)
    data = _rollout_batch(torch.zeros((1, 3)))
    data.pop("prox_logp")

    with pytest.raises(ValueError, match="requires recomputed prox_logp"):
        PPOActor(config, MagicMock()).compute_advantages([data])


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("inf"), float("nan")])
def test_sequence_error_threshold_must_be_positive_and_finite(threshold):
    """Invalid thresholds fail during configuration validation."""
    with pytest.raises(
        ValueError, match="seq_logprob_error_threshold must be positive"
    ):
        PPOActorConfig(seq_logprob_error_threshold=threshold)
