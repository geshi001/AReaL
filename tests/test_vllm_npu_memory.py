# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.mark.vllm
def test_worker_memory_reclamation_does_not_enter_a_collective(monkeypatch):
    """Reclaim locally while peer DP engines may still execute EP forwards."""
    pytest.importorskip("vllm")
    from areal.engine.vllm_ext import vllm_worker_extension as module

    clear = Mock()
    barrier = Mock()
    device = Mock()
    monkeypatch.setattr(module.current_platform, "set_device", device)
    monkeypatch.setattr(module.current_platform, "clear_memory", clear)
    monkeypatch.setattr(module.dist, "barrier", barrier)

    worker = module.VLLMWorkerExtension()
    worker.device = "npu:9"
    worker.areal_release_unused_memory()

    device.assert_called_once_with("npu:9")
    clear.assert_called_once_with()
    barrier.assert_not_called()


@pytest.mark.vllm
@pytest.mark.parametrize(
    "device_type,cleanup", [("npu", True), ("npu", False), ("cuda", True)]
)
def test_pd_resume_prepares_lazy_buffers_only_after_hccl_cleanup(
    monkeypatch, device_type, cleanup
):
    pytest.importorskip("vllm")
    from areal.engine.vllm_ext import vllm_worker_extension as module

    events = []

    def device(selected):
        assert selected == "npu:9"
        events.append("device")

    @contextmanager
    def config_context(config):
        assert config is worker.vllm_config
        events.append("config")
        yield

    monkeypatch.setattr(
        module,
        "current_platform",
        SimpleNamespace(
            device_type=device_type,
            set_device=device,
            clear_memory=lambda: events.append("clear"),
        ),
    )
    monkeypatch.setattr(module, "set_current_vllm_config", config_context)
    memory = SimpleNamespace(
        get_per_process_memory_fraction=Mock(return_value=0.95),
        mem_get_info=Mock(return_value=(40, 100)),
        memory_reserved=Mock(return_value=35),
        set_per_process_memory_fraction=Mock(),
    )
    monkeypatch.setattr(module.torch, "npu", memory)
    worker = module.VLLMWorkerExtension()
    worker.device = "npu:9"
    worker.vllm_config = SimpleNamespace(
        additional_config={
            "rl_config": {"enabled": True, "sleep_mode_extra_cleanup": cleanup}
        }
    )
    worker.execute_dummy_batch = lambda: events.append("dummy")

    worker.areal_prepare_generation()

    expected = ["device", "clear", "config", "dummy", "clear"]
    assert events == (expected if device_type == "npu" and cleanup else [])
    if device_type == "npu" and cleanup:
        memory.set_per_process_memory_fraction.assert_called_once_with(0.7, "npu:9")
    else:
        memory.get_per_process_memory_fraction.assert_not_called()
        memory.set_per_process_memory_fraction.assert_not_called()


@pytest.mark.vllm
def test_pd_resume_memory_budget_uses_original_fraction_on_every_wake(monkeypatch):
    """Reserve native headroom without deducting colocated usage repeatedly."""
    pytest.importorskip("vllm")
    from areal.engine.vllm_ext import vllm_worker_extension as module

    memory = SimpleNamespace(
        get_per_process_memory_fraction=Mock(return_value=0.95),
        mem_get_info=Mock(side_effect=[(40, 100), (35, 100)]),
        memory_reserved=Mock(return_value=35),
        set_per_process_memory_fraction=Mock(),
    )
    monkeypatch.setattr(module.torch, "npu", memory)
    monkeypatch.setattr(
        module,
        "current_platform",
        SimpleNamespace(device_type="npu", set_device=Mock(), clear_memory=Mock()),
    )
    worker = module.VLLMWorkerExtension()
    worker.device = "npu:9"
    worker.vllm_config = SimpleNamespace(
        additional_config={
            "rl_config": {"enabled": True, "sleep_mode_extra_cleanup": True}
        }
    )
    worker.execute_dummy_batch = Mock()
    worker.areal_restore_memory_budget()
    memory.set_per_process_memory_fraction.assert_not_called()
    worker.areal_prepare_generation()
    worker.areal_restore_memory_budget()
    worker.areal_prepare_generation()

    memory.get_per_process_memory_fraction.assert_called_once_with("npu:9")
    assert memory.set_per_process_memory_fraction.call_args_list == [
        call(0.7, "npu:9"),
        call(0.95, "npu:9"),
        call(pytest.approx(0.65), "npu:9"),
    ]
