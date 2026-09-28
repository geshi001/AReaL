# SPDX-License-Identifier: Apache-2.0

"""Node-level Ascend telemetry for scheduler-managed jobs."""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from areal.utils import logging
from areal.utils.ascend_dcmi import DcmiReader, get_reader
from areal.utils.environ import get_bool_env_var

logger = logging.getLogger("DcmiMonitor")

_ENABLED_ENV = "AREAL_DCMI_MONITOR"
_INTERVAL_ENV = "AREAL_DCMI_MONITOR_INTERVAL_SECONDS"
_DEFAULT_INTERVAL_SECONDS = 10.0
_MIN_INTERVAL_SECONDS = 2.0
_WARNING_INTERVAL_SECONDS = 300.0


def dcmi_monitor_enabled() -> bool:
    return get_bool_env_var(_ENABLED_ENV)


def dcmi_monitor_interval() -> float:
    raw = os.getenv(_INTERVAL_ENV, str(_DEFAULT_INTERVAL_SECONDS))
    try:
        interval = float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using %.1fs",
            _INTERVAL_ENV,
            raw,
            _DEFAULT_INTERVAL_SECONDS,
        )
        interval = _DEFAULT_INTERVAL_SECONDS
    if interval <= 0:
        logger.warning(
            "%s=%r must be positive; using %.1fs",
            _INTERVAL_ENV,
            raw,
            _DEFAULT_INTERVAL_SECONDS,
        )
        interval = _DEFAULT_INTERVAL_SECONDS
    if interval < _MIN_INTERVAL_SECONDS:
        logger.warning(
            "DCMI monitor interval %.3fs is too short; clamping to %.1fs",
            interval,
            _MIN_INTERVAL_SECONDS,
        )
        interval = _MIN_INTERVAL_SECONDS
    return interval


def trial_dcmi_monitor_output_dir(
    fileroot: str | Path,
    experiment_name: str,
    trial_name: str,
) -> Path:
    """Return the per-run telemetry directory under ``cluster.fileroot``."""
    return (
        Path(fileroot)
        / "logs"
        / getpass.getuser()
        / experiment_name
        / trial_name
        / "npu_telemetry"
        / new_monitor_run_id()
    )


def new_monitor_run_id() -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def _safe_component(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    return value or "unknown"


def node_output_path(
    output_dir: str | Path,
    *,
    host_ip: str,
    node_id: str,
) -> Path:
    host = _safe_component(host_ip)
    node = _safe_component(node_id)
    return Path(output_dir) / f"{host}__{node}.jsonl"


class NodeDcmiJsonlMonitor:
    """Sample every physical Ascend chip on one node into one JSONL file."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        interval_seconds: float,
        host_ip: str,
        node_id: str,
        hostname: str | None = None,
        reader: DcmiReader | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.interval_seconds = interval_seconds
        self.host_ip = host_ip
        self.node_id = node_id
        self.hostname = hostname or socket.gethostname()
        self._reader = reader
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._last_warning_at = float("-inf")

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_alive:
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"dcmi-monitor-{_safe_component(self.host_ip)}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                self._warn("DCMI monitor thread did not stop within %.1fs", timeout)
        self._thread = None

    def wait_until_ready(self, timeout: float | None = None) -> None:
        """Wait until the first telemetry record is written successfully."""
        if not self._ready_event.wait(timeout):
            raise TimeoutError(
                f"DCMI monitor on {self.host_ip} did not become ready within {timeout}s"
            )
        if self._startup_error is not None:
            raise RuntimeError(
                f"DCMI monitor on {self.host_ip} failed during startup: "
                f"{self._startup_error}"
            ) from self._startup_error
        if not self.is_alive:
            raise RuntimeError(f"DCMI monitor on {self.host_ip} stopped during startup")

    def _fail_startup(self, error: BaseException) -> None:
        self._startup_error = error
        self._ready_event.set()

    def _warn(self, message: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._last_warning_at >= _WARNING_INTERVAL_SECONDS:
            logger.warning(message, *args)
            self._last_warning_at = now

    def _record(self, reader: DcmiReader) -> dict[str, Any]:
        sample_started_at_ns = time.time_ns()
        monotonic_started_at_ns = time.monotonic_ns()
        devices = reader.snapshot()
        sample_finished_at_ns = time.time_ns()
        return {
            "schema_version": 1,
            "sample_started_at_ns": sample_started_at_ns,
            "sample_finished_at_ns": sample_finished_at_ns,
            "sample_duration_ms": (time.monotonic_ns() - monotonic_started_at_ns) / 1e6,
            "hostname": self.hostname,
            "host_ip": self.host_ip,
            "node_id": self.node_id,
            "devices": devices,
        }

    def _run(self) -> None:
        try:
            reader = self._reader or get_reader()
        except Exception as exc:  # noqa: BLE001 - surfaced through readiness handshake
            self._warn("Failed to initialize DCMI on node %s: %s", self.host_ip, exc)
            self._fail_startup(exc)
            return
        if reader is None:
            error = RuntimeError(f"DCMI is unavailable on node {self.host_ip}")
            self._warn("%s; node telemetry is disabled", error)
            self._fail_startup(error)
            return

        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._warn(
                "Cannot create DCMI telemetry directory %s: %s",
                self.output_path.parent,
                exc,
            )
            self._fail_startup(exc)
            return

        logger.info(
            "Starting node DCMI monitor: node=%s output=%s interval=%.1fs",
            self.host_ip,
            self.output_path,
            self.interval_seconds,
        )
        while not self._stop_event.is_set():
            tick_started = time.monotonic()
            try:
                record = self._record(reader)
                with self.output_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, separators=(",", ":")))
                    output.write("\n")
            except Exception as exc:  # noqa: BLE001 - runtime sampling may recover
                self._warn(
                    "Failed to sample or write DCMI telemetry on %s: %s",
                    self.host_ip,
                    exc,
                )
                if not self._ready_event.is_set():
                    self._fail_startup(exc)
                    return
            else:
                self._ready_event.set()

            remaining = self.interval_seconds - (time.monotonic() - tick_started)
            self._stop_event.wait(max(0.0, remaining))

        logger.info("Stopped node DCMI monitor: node=%s", self.host_ip)
