# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from areal.infra.scheduler.dcmi_monitor import (
    NodeDcmiJsonlMonitor,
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
