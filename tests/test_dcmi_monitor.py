# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from areal.infra.scheduler.dcmi_monitor import (
    NodeDcmiJsonlMonitor,
    _HostMetricsReader,
    dcmi_monitor_interval,
    node_output_path,
    trial_dcmi_monitor_output_dir,
)


class _FakeReader:
    def snapshot(self):
        return [
            {
                "observed_at_ns": 123,
                "card_id": 0,
                "device_id": 1,
                "aicore_utilization_pct": 42.0,
                "hbm_used_mb": 16384.0,
                "hbm_total_mb": 65536.0,
                "hbm_usage_pct": 25.0,
            }
        ]


class _FailingReader:
    def snapshot(self):
        raise RuntimeError("DCMI read failed")


def test_node_output_path_is_stable_and_safe(tmp_path):
    path = node_output_path(
        tmp_path,
        host_ip="10.0.0.1",
        node_id="node/id with spaces",
    )

    assert path == tmp_path / "10.0.0.1__node-id-with-spaces.jsonl"


def test_interval_is_clamped_to_safe_minimum(monkeypatch):
    monkeypatch.setenv("AREAL_DCMI_MONITOR_INTERVAL_SECONDS", "0.1")
    assert dcmi_monitor_interval() == 2.0


def test_output_dir_is_scoped_under_fileroot(tmp_path, monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "tester")

    output_dir = trial_dcmi_monitor_output_dir(tmp_path, "experiment", "trial0")

    assert output_dir.parent == (
        tmp_path / "logs" / "tester" / "experiment" / "trial0" / "npu_telemetry"
    )


def test_monitor_writes_one_node_snapshot_per_line(tmp_path):
    output = tmp_path / "node.jsonl"
    monitor = NodeDcmiJsonlMonitor(
        output,
        interval_seconds=2.0,
        host_ip="10.0.0.1",
        node_id="node-1",
        hostname="worker-1",
        reader=_FakeReader(),
    )

    monitor.start()
    monitor.wait_until_ready(timeout=2.0)
    monitor.stop()

    record = json.loads(output.read_text().splitlines()[0])
    assert record["schema_version"] == 1
    assert record["hostname"] == "worker-1"
    assert record["host_ip"] == "10.0.0.1"
    assert record["node_id"] == "node-1"
    assert record["devices"][0]["aicore_utilization_pct"] == 42.0
    assert record["devices"][0]["hbm_used_mb"] == 16384.0
    assert "host_metrics" not in record


def test_monitor_readiness_fails_when_dcmi_is_unavailable(tmp_path, monkeypatch):
    """Report unavailable DCMI as a startup failure instead of false readiness."""
    monkeypatch.setattr("areal.infra.scheduler.dcmi_monitor.get_reader", lambda: None)
    monitor = NodeDcmiJsonlMonitor(
        tmp_path / "node.jsonl",
        interval_seconds=2.0,
        host_ip="10.0.0.1",
        node_id="node-1",
    )

    monitor.start()
    with pytest.raises(RuntimeError, match="DCMI is unavailable"):
        monitor.wait_until_ready(timeout=2.0)
    monitor.stop()


def test_monitor_readiness_requires_first_successful_sample(tmp_path):
    """Surface an initial sample failure through the readiness handshake."""
    monitor = NodeDcmiJsonlMonitor(
        tmp_path / "node.jsonl",
        interval_seconds=2.0,
        host_ip="10.0.0.1",
        node_id="node-1",
        reader=_FailingReader(),
    )

    monitor.start()
    with pytest.raises(RuntimeError, match="DCMI read failed"):
        monitor.wait_until_ready(timeout=2.0)
    monitor.stop()


@pytest.fixture
def host_proc(tmp_path):
    """Provide synthetic node-wide Linux counters without reading the host."""
    (tmp_path / "stat").write_text("cpu 100 0 50 800 20 10 20 0 5 0\ncpu0 0\ncpu1 0\n")
    (tmp_path / "meminfo").write_text(
        "MemTotal: 1000 kB\nMemFree: 100 kB\nMemAvailable: 600 kB\n"
    )
    return tmp_path


def test_host_metrics_first_sample_keeps_cpu_null_and_uses_available_memory(host_proc):
    """Do not invent an initial CPU value or treat reclaimable cache as used."""
    metrics = _HostMetricsReader(host_proc).snapshot()

    assert metrics["scope"] == "host"
    assert metrics["cpu"] == {
        "utilization_pct": None,
        "iowait_pct": None,
        "logical_cpu_count": 2,
        "window_seconds": None,
    }
    assert metrics["memory"] == {
        "total_bytes": 1024000,
        "available_bytes": 614400,
        "used_bytes": 409600,
        "utilization_pct": 40.0,
    }
    assert "errors" not in metrics


def test_host_metrics_cpu_delta_excludes_guest_and_iowait(host_proc, monkeypatch):
    """Use actual elapsed time and exclude double-counted guest counters."""
    times = iter((1_000_000_000, 11_000_000_000))
    monkeypatch.setattr(
        "areal.infra.scheduler.dcmi_monitor.time.monotonic_ns", lambda: next(times)
    )
    reader = _HostMetricsReader(host_proc)
    reader.snapshot()
    (host_proc / "stat").write_text(
        "cpu 120 0 60 850 30 15 25 0 25 0\ncpu0 0\ncpu1 0\n"
    )

    cpu = reader.snapshot()["cpu"]

    assert cpu["utilization_pct"] == pytest.approx(40.0)
    assert cpu["iowait_pct"] == pytest.approx(10.0)
    assert cpu["window_seconds"] == 10.0


@pytest.mark.parametrize(
    "stat",
    [
        "cpu 1 0 1 8 0 0 0 0 0 0\ncpu0 0\ncpu1 0\n",
        "cpu 100 0 50 800 20 10 20 0 5 0\ncpu0 0\ncpu1 0\n",
        "cpu 120 0 60 850 30 15 25 0 25 0\ncpu0 0\n",
    ],
    ids=["counter-reset", "no-counter-progress", "cpu-topology-change"],
)
def test_host_metrics_invalid_delta_reprimes_cpu(host_proc, stat):
    """A reset, empty interval or topology change must not report false load."""
    reader = _HostMetricsReader(host_proc)
    reader.snapshot()
    (host_proc / "stat").write_text(stat)

    metrics = reader.snapshot()

    assert metrics["cpu"]["utilization_pct"] is None
    assert metrics["cpu"]["window_seconds"] is None
    assert metrics["memory"]["utilization_pct"] == 40.0


@pytest.mark.parametrize("missing", ["stat", "meminfo"])
def test_host_metrics_read_failure_preserves_other_metric(host_proc, missing):
    """Expose unavailable counters explicitly without discarding good data."""
    (host_proc / missing).unlink()

    metrics = _HostMetricsReader(host_proc).snapshot()

    failed = "cpu" if missing == "stat" else "memory"
    valid = "memory" if failed == "cpu" else "cpu"
    assert metrics[failed] is None
    assert metrics[valid] is not None
    assert "FileNotFoundError" in metrics["errors"][failed]


@pytest.mark.parametrize(
    "meminfo",
    [
        "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        "MemTotal: 1000 kB\nMemAvailable: 1001 kB\n",
        "MemTotal: 1000 kB\nMemFree: 100 kB\n",
    ],
    ids=["zero-capacity", "invalid-available", "missing-available"],
)
def test_host_metrics_invalid_memory_returns_null(host_proc, meminfo):
    """Do not silently substitute MemFree or report impossible percentages."""
    (host_proc / "meminfo").write_text(meminfo)

    metrics = _HostMetricsReader(host_proc).snapshot()

    assert metrics["memory"] is None
    assert metrics["cpu"] is not None
    assert "memory" in metrics["errors"]


def test_host_metrics_cpu_read_recovery_reprimes_baseline(host_proc):
    """A failed CPU read must clear its baseline before sampling resumes."""
    reader = _HostMetricsReader(host_proc)
    reader.snapshot()
    (host_proc / "stat").write_text("invalid\n")
    assert reader.snapshot()["cpu"] is None
    (host_proc / "stat").write_text(
        "cpu 120 0 60 850 30 15 25 0 25 0\ncpu0 0\ncpu1 0\n"
    )

    metrics = reader.snapshot()

    assert metrics["cpu"]["utilization_pct"] is None
    assert "errors" not in metrics


def test_monitor_host_metrics_failure_preserves_npu_record(host_proc):
    """Keep the existing schema and NPU samples when a host counter fails."""
    monitor = NodeDcmiJsonlMonitor(
        host_proc / "node.jsonl",
        interval_seconds=10.0,
        host_ip="10.0.0.1",
        node_id="node-1",
        collect_host_metrics=True,
    )
    assert monitor._host_reader is not None
    monitor._host_reader = _HostMetricsReader(host_proc)
    (host_proc / "meminfo").unlink()

    record = monitor._record(_FakeReader())

    assert record["schema_version"] == 1
    assert record["devices"] == _FakeReader().snapshot()
    assert record["host_metrics"]["cpu"] is not None
    assert record["host_metrics"]["memory"] is None
    assert record["sample_finished_at_ns"] >= record["sample_started_at_ns"]
    assert record["sample_duration_ms"] >= 0
