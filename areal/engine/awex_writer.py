# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

from areal.utils import logging

logger = logging.getLogger(__name__)


class AwexMegatronWriterAdapter:
    """Adapter that exposes AReaL MegatronEngine to Awex writer API."""

    def __init__(self, engine, meta):
        if getattr(meta, "use_mindspeed", False) or (meta.comm_backend == "hccl"):
            # Ensure MindSpeed patches are enabled before Awex imports Megatron.
            os.environ.setdefault("AWEX_USE_MINDSPEED", "1")
        try:
            from awex.writer.weights_writer import get_weights_exchange_writer
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "Awex is not available. Install awex or ensure it is on PYTHONPATH."
            ) from exc

        self._engine = engine
        self._get_writer = get_weights_exchange_writer
        self.weights_exchange_writer = None

        self.hf_config = engine.hf_config
        self.model = engine.model
        self.engine_name = "mcore"
        self.global_step = -1

        self.meta_server_addr = meta.meta_server_addr or ""
        self.comm_backend = meta.comm_backend or "file"
        self.enable_debug_mode = meta.enable_debug_mode
        self.enable_colocate_mode = meta.enable_colocate_mode

        self.config = {
            "weights_validation_steps": meta.weights_validation_steps,
            "validate_weights_every_n_steps": meta.validate_weights_every_n_steps,
            "dump_weights_list_for_validation": meta.dump_weights_list_for_validation,
            "dump_weights_dir_for_validation": meta.dump_weights_dir_for_validation,
            "disable_weights_exchange_pipeline": meta.disable_weights_exchange_pipeline,
            "debug_mode_config": meta.debug_mode_config,
        }

        self._export_meta_server_env(self.meta_server_addr)

    def _export_meta_server_env(self, meta_server_addr: str) -> None:
        os.environ["AWEX_META_SERVER_ADDR"] = meta_server_addr or ""
        ip, port = (meta_server_addr or ":").split(":")
        os.environ["AWEX_META_SERVER_IP"] = ip
        os.environ["AWEX_META_SERVER_PORT"] = port

    def initialize(self) -> None:
        if self.weights_exchange_writer is not None:
            return
        self.weights_exchange_writer = self._get_writer(self)
        self.weights_exchange_writer.initialize()

    def get_frozen_hf_parameters(self, infer_conf):
        """Distribute actor-owned frozen MTP tensors before Awex builds its plan."""
        if self._engine.mcore_config.enable_mtp_training or not infer_conf.get(
            "has_mtp", False
        ):
            return {}
        import torch
        import torch.distributed as dist
        from awex.models.ascend.qwen3_5 import convert_frozen_mtp_weights

        group = self._engine.cpu_group
        partitions = None

        def prepare_partitions():
            nonlocal partitions
            state = self._engine._frozen_mtp_state
            if state is None:
                raise ValueError("MTP rollout requires actor-owned frozen MTP weights")
            weights = {
                name: value
                for shard in state.shards.values()
                for name, value in shard.items()
            }
            converted = {}
            for layout in infer_conf.get("layouts", [infer_conf]):
                converted.update(
                    convert_frozen_mtp_weights(weights, self.hf_config, layout)
                )
            partitions = [dict() for _ in range(dist.get_world_size(group))]
            sizes = [0] * len(partitions)
            for name, tensor in sorted(
                converted.items(), key=lambda item: -item[1].nbytes
            ):
                owner = min(range(len(sizes)), key=sizes.__getitem__)
                partitions[owner][name] = tensor
                sizes[owner] += tensor.nbytes

        self._engine._run_hf_rank_zero(prepare_partitions)
        local = [None]
        with torch.device("cpu"):
            dist.scatter_object_list(local, partitions, group=group, group_src=0)
        return local[0]

    def set_global_step(self, global_step: int) -> None:
        # Awex writer uses this for logging and synchronization metadata.
        self.global_step = global_step

    def write_weights(self, **kwargs) -> None:
        if self.weights_exchange_writer is None:
            raise RuntimeError("Awex writer not initialized.")
        self.weights_exchange_writer.write_weights(step_id=self.global_step, **kwargs)
        if self.enable_colocate_mode:
            self.release_memory_occupation()

    def save_hf_checkpoint(self, path: str) -> None:
        self._engine._save_model_to_hf(path)

    def release_memory_occupation(self, tags: list[str] | str | None = None) -> None:
        if self.enable_colocate_mode:
            if isinstance(tags, str):
                tags = [tags]
            self._engine.release_memory_occupation(tags)

    def resume_memory_occupation(self, tags: list[str] | str | None = None) -> None:
        if self.enable_colocate_mode:
            if isinstance(tags, str):
                tags = [tags]
            self._engine.resume_memory_occupation(tags)

    def release_grad_memory(self, empty_cache: bool = True) -> None:
        # Placeholder to satisfy Awex TrainingEngine API.
        return None
