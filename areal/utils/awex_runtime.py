# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import multiprocessing
import os
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from areal.api.cli_args import BaseExperimentConfig
from areal.utils.environ import is_single_controller

if TYPE_CHECKING:
    from areal.api.cli_args import AwexConfig


@dataclass
class AwexRuntimeHandle:
    meta_server_addr: str | None = None
    owns_meta_server: bool = False
    _stop_fn: Callable[[], bool] | None = None
    _finalizer: weakref.finalize | None = None
    pools: dict[str, AwexRuntimeHandle] = field(default_factory=dict)

    def close(self) -> None:
        for handle in self.pools.values():
            handle.close()
        if (
            self.owns_meta_server
            and self._finalizer is not None
            and self._finalizer.alive
        ):
            self._finalizer()


def _get_weight_update_engine_config(config: BaseExperimentConfig):
    if hasattr(config, "actor"):
        return config.actor
    if hasattr(config, "model"):
        return config.model
    raise ValueError(
        f"Config {type(config).__name__} must have either 'actor' or 'model' attribute"
    )


def _resolve_meta_server_override() -> str | None:
    for key in ("AREAL_AWEX_META_SERVER_ADDR", "AWEX_META_SERVER_ADDR"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    return None


def _import_meta_server_fns():
    try:
        from awex.meta.meta_server import start_meta_server, stop_meta_server
    except ImportError as exc:
        raise RuntimeError(
            "Awex runtime bootstrap requires the awex package to be installed."
        ) from exc
    return start_meta_server, stop_meta_server


def _safe_stop_meta_server(stop_fn: Callable[[], bool]) -> None:
    stop_fn()


def _meta_server_holder(pipe, stop_event) -> None:
    """Give each auto server its own process-local Awex singleton."""
    start, stop = _import_meta_server_fns()
    try:
        ip, port = start()
        pipe.send(f"{ip}:{port}")
        pipe.close()
        stop_event.wait()
    finally:
        stop()


def _stop_meta_holder(process, stop_event) -> None:
    stop_event.set()
    process.join(timeout=10)
    if process.is_alive():
        process.terminate()
        process.join(timeout=10)


def _start_pd_meta_server(timeout: float) -> AwexRuntimeHandle:
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    stop_event = ctx.Event()
    process = ctx.Process(target=_meta_server_holder, args=(child, stop_event))
    process.start()
    child.close()
    try:
        if not parent.poll(timeout):
            raise TimeoutError("Timed out starting a PD Awex meta server")
        address = parent.recv()
    except BaseException:
        _stop_meta_holder(process, stop_event)
        raise
    finally:
        parent.close()
    handle = AwexRuntimeHandle(meta_server_addr=address, owns_meta_server=True)
    handle._finalizer = weakref.finalize(handle, _stop_meta_holder, process, stop_event)
    return handle


def _prepare_pd_awex_runtime(config) -> AwexRuntimeHandle:
    from areal.infra.pd import pool_awex_config

    handle = AwexRuntimeHandle()
    try:
        for role in ("prefill", "decode"):
            address = pool_awex_config(config, role).meta_server_addr
            if not address or address.lower() == "auto":
                pool = _start_pd_meta_server(config.rollout.setup_timeout)
            else:
                pool = AwexRuntimeHandle(meta_server_addr=address)
            handle.pools[role] = pool
        if (
            handle.pools["prefill"].meta_server_addr
            == handle.pools["decode"].meta_server_addr
        ):
            raise ValueError("PD pools must use distinct Awex meta servers")
        for role, pool in handle.pools.items():
            getattr(config.rollout.pd, role).awex["meta_server_addr"] = (
                pool.meta_server_addr
            )
        # Legacy consumers see the D session; PD-aware code explicitly uses both.
        config.awex.meta_server_addr = handle.pools["decode"].meta_server_addr
        handle.meta_server_addr = config.awex.meta_server_addr
        return handle
    except BaseException:
        handle.close()
        raise


def prepare_awex_runtime(config: BaseExperimentConfig) -> AwexRuntimeHandle:
    engine_config = _get_weight_update_engine_config(config)
    if engine_config.weight_update_mode != "awex":
        return AwexRuntimeHandle()

    if (
        getattr(getattr(config, "rollout", None), "pd", None) is not None
        and config.rollout.scheduling_strategy.type != "colocation"
    ):
        return _prepare_pd_awex_runtime(config)

    awex_cfg: AwexConfig | None = getattr(config, "awex", None)
    if awex_cfg is None:
        raise ValueError("Awex config is required when weight_update_mode is 'awex'.")

    meta_server_addr = _resolve_meta_server_override() or awex_cfg.meta_server_addr
    if meta_server_addr and meta_server_addr.lower() != "auto":
        awex_cfg.meta_server_addr = meta_server_addr
        return AwexRuntimeHandle(meta_server_addr=meta_server_addr)

    if not is_single_controller():
        raise ValueError(
            "AWEX auto-start is supported only in single-controller mode. "
            "Set awex.meta_server_addr explicitly when running in SPMD mode."
        )

    start_meta_server, stop_meta_server = _import_meta_server_fns()
    meta_ip, meta_port = start_meta_server()
    resolved_addr = f"{meta_ip}:{meta_port}"
    handle = AwexRuntimeHandle(
        meta_server_addr=resolved_addr,
        owns_meta_server=True,
        _stop_fn=stop_meta_server,
    )
    handle._finalizer = weakref.finalize(
        handle, _safe_stop_meta_server, stop_meta_server
    )
    awex_cfg.meta_server_addr = resolved_addr
    return handle
