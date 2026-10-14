# SPDX-License-Identifier: Apache-2.0
"""CPU tests for shard ownership and writer-only host copies."""

import hashlib
import json
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from areal.engine.megatron_utils.hf_checkpoint import (
    hf_save_grad_buffers,
    mtp_layer_prefixes,
    save_hf_distributed,
    writer_cpu_weights,
    writer_filenames,
)


class _GradModel:
    """CPU analogue of native DDP's resize-zero/restore-zero storage API."""

    def __init__(self, *, alias=False, overlap=False, overlap_step=False):
        self.param = torch.arange(4, dtype=torch.float32)
        self.grad = self.param.view(2, 2) if alias else torch.ones(4)
        self.view = self.grad.view(2, 2)
        self.buffers = [SimpleNamespace(grad_data=self.grad, grad_data_size=0)]
        self.expert_parallel_buffers = []
        self.ddp_config = SimpleNamespace(overlap_param_gather=overlap)
        self.overlap_param_gather_with_optimizer_step = overlap_step
        self.offloads = 0

    def parameters(self):
        return [self.param]

    def offload_grad_buffers(self, **kwargs):
        assert kwargs == {"synchronize": False, "empty_cache": False}
        self.offloads += 1
        buffer = self.buffers[0]
        buffer.grad_data_size = self.grad.untyped_storage().nbytes()
        self.grad.untyped_storage().resize_(0)

    def restore_grad_buffers(self, **kwargs):
        assert kwargs == {"synchronize": False}
        buffer = self.buffers[0]
        self.grad.untyped_storage().resize_(buffer.grad_data_size)
        self.grad.zero_()
        buffer.grad_data_size = 0


@pytest.mark.parametrize("fail", [False, True])
def test_hf_save_grad_buffers_preserves_weights_and_restores_views(fail):
    """Restoration is required both on successful saves and export failures."""
    model = _GradModel()
    original = model.param.clone()
    platform = SimpleNamespace(synchronize=Mock(), clear_memory=Mock())

    def export():
        with hf_save_grad_buffers([model], platform):
            assert model.grad.untyped_storage().nbytes() == 0
            torch.testing.assert_close(model.param, original, rtol=0, atol=0)
            if fail:
                raise RuntimeError("export failed")

    if fail:
        with pytest.raises(RuntimeError, match="export failed"):
            export()
    else:
        export()
    assert model.offloads == 1
    assert model.buffers[0].grad_data_size == 0
    torch.testing.assert_close(model.view, torch.zeros(2, 2), rtol=0, atol=0)
    torch.testing.assert_close(model.param, original, rtol=0, atol=0)
    model.view.fill_(3)
    torch.testing.assert_close(model.grad, torch.full((4,), 3.0), rtol=0, atol=0)
    assert platform.clear_memory.call_count == 2


@pytest.mark.parametrize(
    "alias,overlap,overlap_step",
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_hf_save_grad_buffers_skips_live_parameter_storage(
    alias, overlap, overlap_step
):
    """Shared parameter buffers and overlapped gathers must not be freed."""
    model = _GradModel(alias=alias, overlap=overlap, overlap_step=overlap_step)
    original_param, original_grad = model.param.clone(), model.grad.clone()
    platform = SimpleNamespace(synchronize=Mock(), clear_memory=Mock())
    with hf_save_grad_buffers([model], platform):
        assert model.grad.untyped_storage().nbytes() > 0
    assert model.offloads == 0
    torch.testing.assert_close(model.param, original_param, rtol=0, atol=0)
    torch.testing.assert_close(model.grad, original_grad, rtol=0, atol=0)
    platform.clear_memory.assert_not_called()


def test_hf_save_grad_buffers_restores_views_when_cache_cleanup_fails():
    """A failed cleanup must not bypass the attempt to restore training buffers."""
    model = _GradModel()
    platform = SimpleNamespace(
        synchronize=Mock(),
        clear_memory=Mock(side_effect=[None, RuntimeError("cache failed")]),
    )
    with pytest.raises(RuntimeError, match="cache failed"):
        with hf_save_grad_buffers([model], platform):
            assert model.grad.untyped_storage().nbytes() == 0
    assert model.buffers[0].grad_data_size == 0
    torch.testing.assert_close(model.view, torch.zeros(2, 2), rtol=0, atol=0)


def test_hf_save_grad_buffers_releases_allocated_storage_with_cached_size():
    """Colocation's manual resume retains the old size after reallocation."""
    model = _GradModel()
    model.buffers[0].grad_data_size = model.grad.untyped_storage().nbytes()
    original = model.param.clone()
    platform = SimpleNamespace(synchronize=Mock(), clear_memory=Mock())
    with hf_save_grad_buffers([model], platform):
        assert model.grad.untyped_storage().nbytes() == 0
    assert model.offloads == 1
    torch.testing.assert_close(model.param, original, rtol=0, atol=0)
    torch.testing.assert_close(model.view, torch.zeros(2, 2), rtol=0, atol=0)


@pytest.mark.parametrize("world_size,stride", [(128, 16), (7, 3), (1, 1)])
def test_writer_filenames_partition_shards(world_size, stride):
    """Every shard has exactly one writer, including uneven rank counts."""
    weight_map = {f"tensor{i}": f"shard{i % 11:02d}" for i in range(23)}
    assigned = [
        writer_filenames(weight_map, rank, world_size, stride)
        for rank in range(world_size)
    ]
    all_names = [name for names in assigned for name in names]
    assert sorted(all_names) == sorted(set(weight_map.values()))
    assert all(not names for rank, names in enumerate(assigned) if rank % stride)


def test_writer_filenames_invalid_stride_raises():
    """Reject invalid configuration before starting the export generator."""
    with pytest.raises(ValueError, match="positive"):
        writer_filenames({"x": "a"}, 0, 1, 0)


def test_writer_cpu_weights_consumes_non_owned_tensors_without_copy():
    """Non-writers still drive the entire collective generator."""
    tensors = [Mock() for _ in range(3)]
    weights = [(f"x{i}", tensor) for i, tensor in enumerate(tensors)]
    result = list(writer_cpu_weights(iter(weights), {"x0": "a"}, set()))
    assert [name for name, _ in result] == [name for name, _ in weights]
    assert all(
        tensor.numel() == 0 and tensor.device.type == "cpu" for _, tensor in result
    )
    for tensor in tensors:
        tensor.cpu.assert_not_called()
        tensor.detach.assert_not_called()


def test_writer_cpu_weights_copies_only_assigned_shard():
    """Unknown/non-owned keys remain available to native strict validation."""
    owned, other, unknown = Mock(), Mock(), Mock()
    result = list(
        writer_cpu_weights(
            [("x", owned), ("y", other), ("unknown", unknown)],
            {"x": "a", "y": "b"},
            {"a"},
        )
    )
    assert (
        result[0][1]
        is owned.detach.return_value.cpu.return_value.contiguous.return_value
    )
    assert result[1][1].numel() == result[2][1].numel() == 0
    owned.detach.assert_called_once()
    other.detach.assert_not_called()
    unknown.detach.assert_not_called()


def test_writer_cpu_weights_verification_matches_bf16_payload():
    """Verification describes exactly the contiguous tensor passed to the writer."""
    tensor = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).T
    verification = {}
    result = list(writer_cpu_weights([("x", tensor)], {"x": "a"}, {"a"}, verification))
    saved = result[0][1]
    torch.testing.assert_close(saved, tensor, rtol=0, atol=0)
    assert saved.is_contiguous()
    assert verification == {
        "x": {
            "shape": [4, 3],
            "dtype": "torch.bfloat16",
            "sha256": hashlib.sha256(
                saved.view(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        }
    }


@pytest.mark.parametrize("mtp_prefix", ["mtp.", "model.layers.78."])
def test_save_hf_distributed_preserves_artifacts_and_mtp_policy(
    monkeypatch, tmp_path, mtp_prefix
):
    """Exercise lazy export consumption under no_grad and native save options."""

    class Source:
        key_to_filename_map = {"x": "b", f"{mtp_prefix}x": "a"}

        def save_generator(self, weights, path, **kwargs):
            assert not torch.is_grad_enabled()
            assert path == str(tmp_path)
            assert kwargs == {
                "strict": False,
                "distributed_save": True,
                "save_every_n_ranks": 2,
                "ignored_source_key_prefixes": (mtp_prefix,),
            }
            saved = list(weights)
            assert len(saved) == 1
            assert not saved[0][1].requires_grad

    module = ModuleType("megatron.bridge.models.hf_pretrained.state")
    module.SafeTensorsStateSource = Source
    monkeypatch.setitem(sys.modules, module.__name__, module)
    quant = ModuleType("modelopt.torch.quantization.utils")
    quant.is_quantized = lambda model: False
    monkeypatch.setitem(sys.modules, quant.__name__, quant)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 4)
    barrier = Mock()
    monkeypatch.setattr("torch.distributed.barrier", barrier)
    artifact_save = Mock()

    def export(model, *, cpu):
        assert cpu is False
        assert not torch.is_grad_enabled()
        yield "x", torch.ones(4, requires_grad=True)

    bridge = SimpleNamespace(
        hf_pretrained=SimpleNamespace(
            state=SimpleNamespace(source=Source()), save_artifacts=artifact_save
        ),
        _model_bridge=SimpleNamespace(ADDITIONAL_FILE_PATTERNS=["*.py"]),
        export_weight_dtype=None,
        export_hf_weights=export,
    )
    save_hf_distributed(
        bridge,
        [object()],
        str(tmp_path),
        source_path="original",
        stride=2,
        mtp_head_dropped=True,
        mtp_prefixes=(mtp_prefix,),
        verify=True,
    )
    artifact_save.assert_called_once_with(
        str(tmp_path), original_source_path="original", additional_files=["*.py"]
    )
    assert barrier.call_count == 2
    manifest = json.loads((tmp_path / "areal-export-rank-00000.json").read_text())
    assert set(manifest) == {"x"}


@pytest.mark.parametrize("nested", [False, True])
def test_mtp_layer_prefixes_preserves_base_layer_boundary(nested):
    """Only appended nextn layers, including multiple heads, are frozen MTP."""
    config = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=2)
    if nested:
        config = SimpleNamespace(text_config=config)
    prefixes = mtp_layer_prefixes(config)
    assert prefixes == ("model.layers.78.", "model.layers.79.")
    assert not "model.layers.77.mlp.weight".startswith(prefixes)
    assert not "model.layers.780.mlp.weight".startswith(prefixes)
    assert mtp_layer_prefixes(SimpleNamespace(mtp_num_hidden_layers=1)) == ()


@pytest.mark.parametrize("nested", [False, True])
def test_glm_mtp_splice_preserves_frozen_head_and_updated_base(tmp_path, nested):
    """GLM names its untrained head as an appended model.layers block."""
    from safetensors.torch import load_file, save_file

    from areal.engine.megatron_utils.frozen_mtp import (
        FrozenMTPState,
        validate_mtp_checkpoint,
    )

    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    base_key, mtp_key = "model.layers.77.norm.weight", "model.layers.78.eh_proj.weight"
    source_weights = {base_key: torch.zeros(2), mtp_key: torch.arange(4.0)}
    shard = "model-00001.safetensors"
    save_file(source_weights, str(source / shard))
    save_file({base_key: torch.ones(2)}, str(output / shard))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: shard for key in source_weights}})
    )
    config = {"num_hidden_layers": 78, "num_nextn_predict_layers": 1}
    if nested:
        config = {"text_config": config}
    (source / "config.json").write_text(json.dumps(config))
    (output / "config.json").write_text(json.dumps(config))
    validate_mtp_checkpoint(str(source))
    state = FrozenMTPState.load(str(source))
    assert set(state.shards[shard]) == {mtp_key}
    state.export(str(output))

    restored = load_file(str(output / shard))
    torch.testing.assert_close(restored[base_key], torch.ones(2), rtol=0, atol=0)
    torch.testing.assert_close(
        restored[mtp_key], source_weights[mtp_key], rtol=0, atol=0
    )
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {key: shard for key in source_weights}
    assert index["metadata"]["total_size"] == 24
    saved_config = json.loads((output / "config.json").read_text())
    assert (
        saved_config.get("text_config", saved_config)["num_nextn_predict_layers"] == 1
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_writer_cpu_weights_fingerprints_scalar(dtype):
    """Scalar tensors are valid safetensors payloads too."""
    verification = {}
    saved = list(
        writer_cpu_weights(
            [("x", torch.tensor(1, dtype=dtype))], {"x": "a"}, {"a"}, verification
        )
    )
    assert saved[0][1].shape == torch.Size([])
    assert verification["x"]["shape"] == []


def test_writer_cpu_weights_non_owner_releases_previous_payload():
    """The native consumer must not retain a full non-owned device payload."""
    references = []

    class Weights:
        def __iter__(self):
            return self

        def __next__(self):
            if len(references) == 2:
                raise StopIteration
            assert all(reference() is None for reference in references)
            tensor = torch.ones(8)
            references.append(weakref.ref(tensor))
            return "x", tensor

    for _, tensor in writer_cpu_weights(Weights(), {"x": "a"}, set()):
        assert tensor.numel() == 0
    assert len(references) == 2


def test_writer_cpu_weights_async_fingerprint_matches_payload():
    """Background verification reads the same immutable, detached CPU copy."""
    verification = {}
    tensor = torch.arange(4, dtype=torch.bfloat16)
    with ThreadPoolExecutor(max_workers=1) as executor:
        saved = list(
            writer_cpu_weights(
                [("x", tensor)], {"x": "a"}, {"a"}, verification, executor
            )
        )
        fingerprint = verification["x"].result()
    assert fingerprint["shape"] == [4]
    assert (
        fingerprint["sha256"]
        == hashlib.sha256(saved[0][1].view(torch.uint8).numpy().tobytes()).hexdigest()
    )
