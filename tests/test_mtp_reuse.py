# SPDX-License-Identifier: Apache-2.0

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.test_megatron_bridge_config import _load_function
from tests.test_megatron_loss_normalization import _bind_per_token_loss_methods

from areal.api.cli_args import MicroBatchSpec
from areal.engine.megatron_utils.mtp import (
    _DeferredMTPLoss,
    _mtp_loss,
    _wrap_forward_for_mtp_kwargs,
    prepare_mtp_mask,
)
from areal.utils.data import MicroBatchList
from areal.utils.functional.loss_aggregation import PolicyGradientReduction


@pytest.fixture
def mtp_scaler(monkeypatch):
    module = pytest.importorskip("megatron.core.transformer.multi_token_prediction")
    monkeypatch.setattr(
        module.MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0)
    )
    return module.MTPLossAutoScaler


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("filtering", ["partial", "all", "initially_empty"])
def test_mtp_reuse_matches_prefiltered_joint_gradients(
    mtp_scaler, per_token, split, filtering
):
    """One forward keeps PG/CE masks and global denominators independent."""
    policy = torch.nn.Parameter(torch.linspace(0.2, 0.8, 12, dtype=torch.float64))
    draft = torch.nn.Parameter(torch.linspace(0.3, 0.9, 12, dtype=torch.float64))
    head = torch.nn.Parameter(torch.tensor([[1.0], [-1.0]], dtype=torch.float64))
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]])
    if filtering == "initially_empty":
        mask.zero_()
    eligible = mask.clone()
    eligible[1] = 0
    if filtering == "all":
        eligible.zero_()
    numerator = eligible.clone()
    numerator[2] = 0  # RS removes PG numerator only, not MTP supervision.
    mtp_mask, _ = prepare_mtp_mask(eligible)
    mtp_mask = torch.roll(mtp_mask, -1, -1)
    mtp_mask[..., -1] = 0
    coefficient = 0.3
    ce = F.cross_entropy(
        torch.stack((draft, -draft), -1),
        torch.zeros(12, dtype=torch.long),
        reduction="none",
    ).reshape_as(mask)
    oracle = (
        policy.reshape_as(mask).square() * numerator
    ).sum() / eligible.sum().clamp_min(1) + coefficient * (
        ce * mtp_mask
    ).sum() / mtp_mask.sum().clamp_min(1)
    expected = torch.autograd.grad(oracle, (policy, draft))
    partitions = [[0], [1], [2]] if split else [[0, 1, 2]]
    inputs = [
        {
            "input_ids": torch.zeros(len(rows), 4, dtype=torch.long),
            "loss_mask": mask[rows].clone(),
            "rows": rows,
        }
        for rows in partitions
    ]
    batches = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(),
        mbs=inputs,
        group_lens=[len(rows) for rows in partitions],
        padded_mbs=[dict(batch) for batch in inputs],
        padding_lengths=[0] * len(inputs),
    )
    namespace = {
        "torch": torch,
        "dist": SimpleNamespace(
            all_reduce=lambda *a, **kw: None, broadcast=lambda *a, **kw: None
        ),
        "mpu": SimpleNamespace(
            get_data_parallel_group=lambda **kw: None,
            get_data_parallel_world_size=lambda **kw: 1,
            get_context_parallel_world_size=lambda: 1,
            get_context_parallel_rank=lambda: 0,
            is_pipeline_last_stage=lambda **kw: True,
            get_pipeline_model_parallel_last_rank=lambda: 0,
            get_pipeline_model_parallel_group=lambda: None,
        ),
        "get_model_config": lambda model: model.config,
        "unwrap_to_gpt_model": lambda model: model,
    }
    source = "areal/engine/megatron_engine.py"
    train = _load_function(source, "train_batch", namespace)
    compute = _load_function(source, "_compute_logprobs_and_loss", namespace)
    build = _load_function(source, "_build_per_token_loss_output", namespace)

    def zero_grad():
        for parameter in (policy, draft):
            if parameter.grad is not None:
                parameter.grad.zero_()

    def scale_gradients(scale):
        for parameter in (policy, draft):
            parameter.grad.mul_(scale)

    engine = SimpleNamespace(
        _ensure_ready=lambda: None,
        optimizer_zero_grad=zero_grad,
        optimizer_step=lambda: {},
        _normalize_batch_input=lambda data: ({}, None),
        _prepare_mb_list=lambda data: batches,
        mcore_config=SimpleNamespace(enable_mtp_training=True),
        config=SimpleNamespace(
            is_critic=True,
            seq_logprob_error_threshold=2.0,
            uses_training_logprob_filter=lambda: True,
        ),
        model=[
            SimpleNamespace(
                config=SimpleNamespace(
                    calculate_per_token_loss=per_token,
                    moe_aux_loss_coeff=0.0,
                    moe_z_loss_coeff=None,
                ),
                mtp_process=True,
                mtp=torch.nn.ParameterList([draft]),
                scale_gradients=scale_gradients,
            )
        ],
        enable_tree_training=False,
        device="cpu",
    )
    _bind_per_token_loss_methods(engine, namespace)
    engine._compute_logprobs_and_loss = functools.partial(compute, engine)
    engine._build_per_token_loss_output = functools.partial(build, engine)

    def projection(hidden, weight, **kwargs):
        return hidden @ weight.t(), None

    projection.weight = head

    class Model:
        def forward(self, hidden):
            return _mtp_loss(
                hidden,
                None,
                None,
                projection,
                None,
                None,
                True,
                lambda labels, logits: F.cross_entropy(
                    logits.transpose(0, 1).reshape(-1, 2),
                    labels.reshape(-1),
                    reduction="none",
                ).reshape_as(labels),
                SimpleNamespace(mtp_loss_scaling_factor=coefficient),
            )

    _wrap_forward_for_mtp_kwargs(Model)
    forwarded = []

    def forward_backward(microbatches, process_output, forward_only):
        assert not forward_only
        counts = []
        for mb in microbatches:
            rows = mb.orig_mb["rows"]
            forwarded.append(rows)
            hidden = torch.cat(
                (
                    policy.reshape_as(mask)[rows].t().unsqueeze(-1),
                    draft.reshape_as(mask)[rows].t().unsqueeze(-1),
                )
            )
            kwargs = mb.padded_mb["mtp_kwargs"]
            assert kwargs["deferred"] is mb.orig_mb["_mtp_loss"]
            output = Model().forward(hidden, mtp_kwargs=kwargs).transpose(0, 1)
            result = process_output(output, mb.orig_mb)
            mtp_scaler.set_loss_scale(
                torch.tensor(1.0 if per_token else 1 / len(microbatches))
            )
            if per_token:
                loss, count = result
                counts.append(count)
                loss.backward()
            else:
                result *= 1.0
                result /= len(microbatches)
                result.backward()
        for parameter in (policy, draft):
            if per_token:
                parameter.grad.div_(torch.stack(counts).sum().clamp_min(1))
            parameter.main_grad = parameter.grad

    engine.forward_backward_batch = forward_backward

    def loss_fn(output, batch):
        rows = batch["rows"]
        batch["loss_mask"] = eligible[rows]
        count = eligible[rows].sum()
        return (output.square() * numerator[rows]).sum() / count.clamp_min(1), count

    train(engine, {}, loss_fn, PolicyGradientReduction().normalizer_fn)
    assert forwarded == partitions
    for parameter, gradient in zip((policy, draft), expected):
        torch.testing.assert_close(parameter.grad, gradient, rtol=1e-6, atol=1e-8)
    assert head.grad is None


@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_deferred_mtp_packed_gate_respects_cp_and_padding(mtp_scaler, cp_size):
    """A rejected row and an added padding sequence contribute no MTP loss."""
    lengths = torch.tensor([8, 16, 8]) // cp_size
    losses = torch.ones(1, int(lengths.sum()), requires_grad=True)
    batch = {"scale": torch.tensor(1.0), "metrics": torch.zeros(2)}
    deferred = _DeferredMTPLoss(batch)
    deferred.capture(
        losses,
        torch.ones_like(losses),
        1.0,
        SimpleNamespace(cu_seqlens_q=torch.tensor([0, 8, 24, 32])),
        SimpleNamespace(size=lambda: cp_size),
    )
    main = torch.tensor(0.0, requires_grad=True)
    result = deferred.apply(
        main, torch.tensor([0, 1, 1, 0, 0]), torch.tensor([0, 3, 5])
    )
    result.backward()
    expected = torch.cat(
        (torch.ones(int(lengths[0])), torch.zeros(int(lengths[1:].sum())))
    ).unsqueeze(0)
    torch.testing.assert_close(losses.grad, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        batch["metrics"], torch.full((2,), float(lengths[0])), rtol=0, atol=0
    )
