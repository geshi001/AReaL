# SPDX-License-Identifier: Apache-2.0

import base64

import numpy as np
import pytest
import torch

from areal.engine.r3.asserts import R3Error
from areal.engine.r3.preprocess import (
    decode_sglang_routed_experts,
    preprocess_routed_experts_batch,
)


def _encode_int32(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.int32).tobytes()).decode("utf-8")


def test_decode_sglang_routed_experts_valid_payload_returns_2d_array():
    raw = np.arange(12, dtype=np.int32).reshape(3, 4)

    decoded = decode_sglang_routed_experts(
        _encode_int32(raw),
        prompt_tokens=2,
        completion_tokens=2,
        source="test",
    )

    np.testing.assert_array_equal(decoded, raw)


def test_decode_sglang_routed_experts_bad_shape_raises_clear_error():
    raw = np.arange(5, dtype=np.int32)

    with pytest.raises(R3Error, match="cannot be reshaped"):
        decode_sglang_routed_experts(
            _encode_int32(raw),
            prompt_tokens=2,
            completion_tokens=2,
            source="test",
        )


def test_preprocess_routed_experts_flat_dim_mismatch_raises():
    raw = np.ones((3, 5), dtype=np.int32)

    with pytest.raises(R3Error, match="flat_dim"):
        preprocess_routed_experts_batch(
            [raw],
            seq_lens=[4],
            num_moe_layers=2,
            topk=2,
        )


@pytest.mark.parametrize("flatten", [False, True])
def test_preprocess_routed_experts_drops_leading_dense_layer_slots(flatten):
    moe_layers = np.arange(1, 13, dtype=np.int32).reshape(3, 2, 2)
    dense_layer = np.zeros((3, 1, 2), dtype=np.int32)
    raw = np.concatenate([dense_layer, moe_layers], axis=1)
    if flatten:
        raw = raw.reshape(3, -1)

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[4],
        num_moe_layers=2,
        topk=2,
    )

    routed = out["routed_experts"]
    valid = out["r3_routing_valid"]
    assert routed.shape == (1, 4, 2, 2)
    assert valid.tolist() == [True]
    torch.testing.assert_close(
        routed[0, :3],
        torch.as_tensor(moe_layers, dtype=torch.int32),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(routed[0, 3], routed[0, 2], rtol=0, atol=0)


@pytest.mark.parametrize("flatten", [False, True])
def test_preprocess_vllm_routes_selects_configured_moe_layers(flatten):
    raw = np.arange(3 * 5 * 2, dtype=np.int32).reshape(3, 5, 2)
    expected = torch.as_tensor(raw[:, [1, 3], :], dtype=torch.int32)
    if flatten:
        raw = raw.reshape(3, -1)

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[4],
        num_moe_layers=2,
        topk=2,
        moe_layer_indices=(1, 3),
    )

    torch.testing.assert_close(out["routed_experts"][0, :3], expected, rtol=0, atol=0)
    assert out["r3_routing_valid"].tolist() == [True]


@pytest.mark.parametrize("flatten", [False, True])
def test_preprocess_routed_experts_interleaved_layer_slots_raises(flatten):
    """Never silently select slots 3/4/5 when MoE layers are 0/2/4."""
    raw = np.zeros((3, 6, 2), dtype=np.int32)
    raw[:, [0, 2, 4], :] = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32)
    if flatten:
        raw = raw.reshape(3, -1)

    with pytest.raises(R3Error, match="Cannot discard nonzero"):
        preprocess_routed_experts_batch([raw], seq_lens=[4], num_moe_layers=3, topk=2)


def test_preprocess_routed_experts_fills_legal_missing_last_token():
    raw = np.arange(1, 13, dtype=np.int32).reshape(3, 4)

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[4],
        num_moe_layers=2,
        topk=2,
    )

    routed = out["routed_experts"]
    valid = out["r3_routing_valid"]
    assert routed.shape == (1, 4, 2, 2)
    assert valid.tolist() == [True]
    torch.testing.assert_close(routed[0, 3], routed[0, 2], rtol=0, atol=0)


def test_preprocess_routed_experts_missing_nonfinal_rows_marks_invalid():
    raw = np.arange(1, 9, dtype=np.int32).reshape(2, 4)

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[4],
        num_moe_layers=2,
        topk=2,
    )

    assert out["r3_routing_valid"].tolist() == [False]


def test_preprocess_routed_experts_preserves_legal_expert_zero_rows():
    raw = np.array(
        [
            [1, 2, 3, 4],
            [0, 0, 0, 0],
            [5, 6, 7, 8],
        ],
        dtype=np.int32,
    )

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[4],
        num_moe_layers=2,
        topk=2,
    )

    assert out["r3_routing_valid"].tolist() == [True]
    assert torch.count_nonzero(out["routed_experts"][0, 1]) == 0


def test_preprocess_routed_experts_none_marks_invalid_without_fake_routing():
    out = preprocess_routed_experts_batch(
        [None],
        seq_lens=[3],
        num_moe_layers=2,
        topk=2,
    )

    assert out["r3_routing_valid"].tolist() == [False]
    assert out["routed_experts"].dtype == torch.int32
    assert torch.count_nonzero(out["routed_experts"]) == 0


def test_preprocess_routed_experts_single_expert_zero_row_is_valid():
    raw = np.zeros((2, 2, 1), dtype=np.int32)

    out = preprocess_routed_experts_batch(
        [raw],
        seq_lens=[3],
        num_moe_layers=2,
        topk=1,
    )

    assert out["r3_routing_valid"].tolist() == [True]
    assert torch.count_nonzero(out["routed_experts"]) == 0


@pytest.mark.parametrize("flatten", [False, True])
def test_preprocess_native_uint8_matches_int32_layer_selection_and_padding(flatten):
    from areal.infra.rpc.serialization import deserialize_value, serialize_value

    raw = np.arange(3 * 5 * 2, dtype=np.uint8).reshape(3, 5, 2)
    raw[2, 3, 1] = 255
    if flatten:
        raw = raw.reshape(3, -1)
    kwargs = dict(
        seq_lens=[4, 2, 3],
        num_moe_layers=2,
        topk=2,
        moe_layer_indices=(1, 3),
        max_seq_len=5,
    )

    out = preprocess_routed_experts_batch([raw, raw[:1], None], **kwargs)
    reference = preprocess_routed_experts_batch(
        [raw.astype(np.int32), raw[:1].astype(np.int32), None], **kwargs
    )

    assert out["routed_experts"].dtype == torch.uint8
    assert out["routed_experts"][0, 2, 1, 1] == 255
    assert out["r3_routing_valid"].tolist() == [True, True, False]
    torch.testing.assert_close(
        out["routed_experts"].int(), reference["routed_experts"], rtol=0, atol=0
    )
    torch.testing.assert_close(out["r3_routing_valid"], reference["r3_routing_valid"])
    restored = deserialize_value(serialize_value(out))
    torch.testing.assert_close(
        restored["routed_experts"], out["routed_experts"], rtol=0, atol=0
    )


@pytest.mark.parametrize("legacy_dtype,value", [(np.int32, -1), (np.uint16, 256)])
def test_preprocess_mixed_routing_dtypes_preserves_legacy_int32(legacy_dtype, value):
    native = np.full((2, 2, 2), 255, dtype=np.uint8)
    legacy = np.full((2, 2, 2), value, dtype=legacy_dtype)

    out = preprocess_routed_experts_batch(
        [native, legacy], seq_lens=[3, 3], num_moe_layers=2, topk=2
    )

    assert out["routed_experts"].dtype == torch.int32
    assert out["r3_routing_valid"].tolist() == [True, True]
    assert torch.all(out["routed_experts"][0] == 255)
    assert torch.all(out["routed_experts"][1] == value)
