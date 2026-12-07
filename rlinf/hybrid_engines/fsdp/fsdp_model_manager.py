# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from typing import ContextManager, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq

from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.tokenizers import hf_tokenizer
from rlinf.hybrid_engines.fsdp import (
    FSDP,
    FSDPModule,
)
from rlinf.hybrid_engines.fsdp.model_weight_ema import ModelWeightEMA
from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase
from rlinf.hybrid_engines.fsdp.utils import (
    create_device_mesh,
    get_lr_scheduler,
)
from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger
from rlinf.utils.utils import (
    collect_param_names_need_sync,
    warmup_optimizer_state,
)

warnings.filterwarnings(
    "ignore",
    message=".*NO_SHARD.*full_state_dict.*",
    category=UserWarning,
)


class FSDPModelManager:
    """
    FSDP Model Manager for RL training
    """

    def __init__(self, cfg: DictConfig, world_size: int, rank: int) -> None:
        """
        Initialize FSDP Model Manager.

        Args:
            cfg: actor config in yaml file.
            world_size: total number of FSDP actor processes.
        """
        self._cfg = cfg
        self._logger = get_logger()
        self.torch_dtype = torch_dtype_from_precision(self._cfg.model.precision)
        if self.torch_dtype != torch.float32:
            self._logger.warning(
                "Provided there is sufficient GPU memory, "
                "set the actor.model.precision parameter to fp32 "
                "to allow the optimizer to run in fp32 for better convergence. "
                "Meanwhile, setting mixed_precision.param_dtype to 16-bit dtype "
                "can help maximize speed, as it will automatically "
                "convert fp32 to fp16 during operator execution."
            )

        self.optimizer_steps = 0
        self.critic_warmup_steps = 0
        if self._cfg.get("optim", {}).get(
            "critic_warmup_steps", None
        ) and self._cfg.model.get("add_value_head", False):
            self.critic_warmup_steps = self._cfg.optim.critic_warmup_steps
        self.store_requires_grad_param_name = []
        self.trainable_param_names = []

        if cfg.get("tokenizer", {}).get("tokenizer_model", None) is not None:
            self.tokenizer = hf_tokenizer(cfg.tokenizer.tokenizer_model)

        self._device_mesh = create_device_mesh(world_size)
        self._dp_group = (
            self._device_mesh["ddp"].get_group()
            if "ddp" in self._device_mesh.mesh_dim_names
            else None
        )

        self._strategy = FSDPStrategyBase.create(
            self._cfg, world_size, self._dp_group, self._logger
        )
        self.amp_context = self._create_amp_context()

        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self.is_weight_offloaded = False
        self.is_optimizer_offloaded = False

        # Bucket capacity for weight sync (in bytes), default 128MB
        self.bucket_capacity = cfg.get("sync_bucket_capacity", 128 * 1024 * 1024)

        self.param_names_need_sync: list[str] = None
        self._model_weight_ema: ModelWeightEMA | None = None

    def _create_amp_context(self) -> ContextManager:
        """
        Create AMP context manager based on configuration.

        Returns:
            A context manager for automatic mixed precision (AMP) if enabled,
            otherwise a null context manager.
        """
        from contextlib import nullcontext

        if not self._cfg.fsdp_config.amp_autocast.enabled:
            self._logger.info("[FSDP] AMP is disabled.")
            return nullcontext()

        precision = torch_dtype_from_precision(
            self._cfg.fsdp_config.amp_autocast.precision
        )

        self._logger.info(f"[FSDP] AMP is enabled with precision: {precision}.")

        return torch.amp.autocast(device_type="cuda", dtype=precision)

    def model_provider_func(self) -> torch.nn.Module:
        """
        Initialize model used by FSDP actor

        Returns:
            model: the initialized model.
        """
        cfg = self._cfg
        use_gptq = cfg.model.get("gptq_model", False)
        load_in_8bit = cfg.model.get("load_in_8bit", False)

        use_triton = cfg.get("use_triton", True)

        assert Worker.torch_platform.is_available(), (
            f"Accelerator type {Worker.torch_device_type} is not available."
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"{Worker.torch_device_type}:{local_rank}")

        model_config = AutoConfig.from_pretrained(
            cfg.model.model_path,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

        if use_gptq:
            from auto_gptq import AutoGPTQForCausalLM  # type: ignore[import-not-found]

            model_wrapper = AutoGPTQForCausalLM.from_quantized(
                cfg.model.model_path,
                device=device,
                use_triton=use_triton,
            )
            model = model_wrapper.model
        elif load_in_8bit:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_path,
                config=model_config,
                load_in_8bit=True,
            )
        else:
            if type(model_config) in AutoModelForVision2Seq._model_mapping.keys():
                auto_model_class = AutoModelForVision2Seq
            else:
                auto_model_class = AutoModelForCausalLM

            model = auto_model_class.from_pretrained(
                cfg.model.model_path,
                torch_dtype=self.torch_dtype,
                config=model_config,
                trust_remote_code=True,
            )

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if cfg.fsdp_config.use_liger_kernel:
            self._optimize_with_liger_kernel(model)

        return model

    def _optimize_with_liger_kernel(self, model: torch.nn.Module) -> None:
        """
        Replace model modules with liger-kernel optimized modules.

        Args:
            model: the model to be optimized.
        """
        if self._cfg.model.get("gptq_model", False) or self._cfg.model.get(
            "load_in_8bit", False
        ):
            self._logger.info(
                "[FSDP] Skip using liger-kernel optimized modules for GPTQ/8bit models."
            )
            return
        try:
            from liger_kernel.transformers import (
                apply_liger_kernel_to_qwen2,
                apply_liger_kernel_to_qwen2_5_vl,
                apply_liger_kernel_to_qwen3_moe,
                apply_liger_kernel_to_qwen3_vl,
                apply_liger_kernel_to_qwen3_vl_moe,
            )

            LIGER_COMMON_KWARGS = {
                "rope": True,
                "rms_norm": True,
                "swiglu": True,
                "fused_linear_cross_entropy": True,
            }

            _liger_func_by_model = {
                SupportedModel.QWEN2_5: apply_liger_kernel_to_qwen2,
                SupportedModel.QWEN2_5_VL: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN2_5_VL_SFT: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN3_VL_SFT: apply_liger_kernel_to_qwen3_vl,
                SupportedModel.QWEN3_MOE: apply_liger_kernel_to_qwen3_moe,
                SupportedModel.QWEN3_VL_MOE_SFT: apply_liger_kernel_to_qwen3_vl_moe,
            }

            MODEL_LIGER_KERNEL_APPLY_FUNC = {
                model_type: (apply_fn, dict(LIGER_COMMON_KWARGS))
                for model_type, apply_fn in _liger_func_by_model.items()
            }

            model_type = SupportedModel(self._cfg.model.get("model_type", "").lower())
            if model_type in MODEL_LIGER_KERNEL_APPLY_FUNC:
                apply_func, apply_kwargs = MODEL_LIGER_KERNEL_APPLY_FUNC[model_type]
                apply_func(
                    model=model,
                    **apply_kwargs,
                )
                self._logger.info(
                    f"[FSDP] Applied liger-kernel optimizations for model_type: {model_type.value}, used kwargs: {apply_kwargs}"
                )
            else:
                self._logger.info(
                    f"[FSDP] No liger-kernel optimizations applied for model_type: {model_type.value}"
                )
                return
        except Exception as e:
            self._logger.warning(f"[FSDP] Liger kernels not applied: {e}")

    def setup_model_and_optimizer(self) -> None:
        """
        Setup model, lr_scheduler, optimizer and grad_scaler.
        """
        module = self.model_provider_func()

        # Enable gradient checkpointing if configured
        gradient_checkpointing_enabled = self._cfg.fsdp_config.get(
            "gradient_checkpointing", False
        )
        # OpenPI's paired PaliGemma/expert forward otherwise force-enables expert
        # checkpointing during training.  Propagate the explicit RLinf choice so
        # the model wrapper can enforce both the enabled and disabled cases.
        setattr(
            module,
            "_rlinf_gradient_checkpointing_enabled",
            gradient_checkpointing_enabled,
        )
        if gradient_checkpointing_enabled:
            use_reentrant = self._cfg.fsdp_config.get(
                "gradient_checkpointing_use_reentrant", True
            )
            self._logger.info(
                f"[FSDP] Enabling gradient checkpointing with use_reentrant={use_reentrant}"
            )
            if use_reentrant:
                # use_reentrant=True is the default for HuggingFace models.
                # We pass no arguments to stay compatible with openpi's
                # PI0Pytorch.gradient_checkpointing_enable, which takes none.
                module.gradient_checkpointing_enable()
            else:
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
                )
        else:
            self._logger.info("[FSDP] Gradient checkpointing is disabled")

        # here record the original trainable parameters' names before FSDP wrapping
        # persist buffers' names are also recorded, which will be used for weight syncing.
        self.trainable_param_names = self._collect_trainable_param_names(module)
        self.param_names_need_sync = collect_param_names_need_sync(module)
        trainable_numel = sum(
            parameter.numel()
            for parameter in module.parameters()
            if parameter.requires_grad
        )
        frozen_numel = sum(
            parameter.numel()
            for parameter in module.parameters()
            if not parameter.requires_grad
        )
        parameter_dtypes = {}
        trainable_parameter_dtypes = {}
        frozen_parameter_dtypes = {}
        for parameter in module.parameters():
            dtype = str(parameter.dtype)
            parameter_dtypes[dtype] = parameter_dtypes.get(dtype, 0) + 1
            target = (
                trainable_parameter_dtypes
                if parameter.requires_grad
                else frozen_parameter_dtypes
            )
            target[dtype] = target.get(dtype, 0) + 1
        mixed_precision = self._cfg.fsdp_config.mixed_precision
        self._logger.info(
            "[FSDP] precision audit: model=%s param=%s reduce=%s buffer=%s "
            "amp_enabled=%s grad_scaler_enabled=%s trainable_tensors=%d "
            "trainable_numel=%d frozen_numel=%d parameter_tensor_dtypes=%s "
            "trainable_parameter_dtypes=%s frozen_parameter_dtypes=%s",
            self._cfg.model.precision,
            mixed_precision.param_dtype,
            mixed_precision.reduce_dtype,
            mixed_precision.buffer_dtype,
            self._cfg.fsdp_config.amp_autocast.enabled,
            self._cfg.fsdp_config.grad_scaler.enabled,
            len(self.trainable_param_names),
            trainable_numel,
            frozen_numel,
            parameter_dtypes,
            trainable_parameter_dtypes,
            frozen_parameter_dtypes,
        )

        # build model, optimizer, lr_scheduler, grad_scaler
        self.model = self._strategy.wrap_model(
            model=module, device_mesh=self._device_mesh
        )
        self.optimizer = self.build_optimizer(
            model=self.model, enable_critic_warmup=self.critic_warmup_steps > 0
        )
        self._initialize_model_weight_ema()

        self.lr_scheduler = self.build_lr_scheduler(
            optimizer=self.optimizer, optim_config=self._cfg.optim
        )

        assert self._cfg.fsdp_config.get("grad_scaler") is not None, (
            "fsdp_config.grad_scaler must be initialized before this step."
        )

        kwargs = {}
        for key in ["init_scale", "growth_interval"]:
            value = self._cfg.fsdp_config.grad_scaler.get(key, None)
            if value is not None:
                kwargs[key] = value
        self.grad_scaler = self.build_grad_scaler(
            self._cfg.fsdp_config.grad_scaler.get("enabled", False), **kwargs
        )

    def get_model_state_dict(
        self,
        cpu_offload: bool,
        full_state_dict: bool,
        ignore_frozen_params: bool = False,
    ) -> dict:
        """
        Get the model state dict according to the specified options.

        Args:
            - cpu_offload (bool): Whether returned state_dict's value will be offloaded to CPU
                If true, will be copied to CPU memory, or just keep a reference to the original GPU tensor.
            - full_state_dict (bool): Whether to get the full state dict.

        Returns:
            - dict: The state dict of the FSDP wrapped model according to the specified options
        """
        state_dict = self._strategy.get_model_state_dict(
            self.model,
            cpu_offload,
            full_state_dict,
            ignore_frozen_params=ignore_frozen_params,
        )
        return state_dict

    @staticmethod
    def _normalize_fsdp_param_name(name: str) -> str:
        for prefix in ("_orig_mod.", "module.", "_fsdp_wrapped_module."):
            while name.startswith(prefix):
                name = name[len(prefix) :]
        return name.replace("._fsdp_wrapped_module.", ".")

    @classmethod
    def _collect_trainable_param_names(cls, module: nn.Module) -> list[str]:
        return list(
            dict.fromkeys(
                cls._normalize_fsdp_param_name(name)
                for name, param in module.named_parameters(remove_duplicate=False)
                if param.requires_grad
            )
        )

    def _checkpoint_trainable_param_names(self) -> list[str]:
        trainable_param_names = getattr(self, "trainable_param_names", None)
        if trainable_param_names:
            return list(
                dict.fromkeys(
                    self._normalize_fsdp_param_name(name)
                    for name in trainable_param_names
                )
            )
        return list(
            dict.fromkeys(
                self._normalize_fsdp_param_name(name)
                for name, param in self.model.named_parameters()
                if param.requires_grad and "_flat_param" not in name
            )
        )

    def _optimizer_parameter_entries(self) -> list[tuple[str, nn.Parameter]]:
        """Return unique optimizer parameters and their stable wrapped names."""
        model_names = {
            id(parameter): self._normalize_fsdp_param_name(name)
            for name, parameter in self.model.named_parameters()
        }
        entries = []
        seen = set()
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                parameter_id = id(parameter)
                if parameter_id in seen:
                    continue
                seen.add(parameter_id)
                fallback_name = f"optimizer_parameter_{len(entries)}"
                entries.append(
                    (model_names.get(parameter_id, fallback_name), parameter)
                )
        return entries

    def _initialize_model_weight_ema(self) -> None:
        decay = self._cfg.get("model_weight_ema_decay", None)
        if decay is None:
            self._model_weight_ema = None
            return
        if self.critic_warmup_steps > 0:
            raise ValueError(
                "model_weight_ema_decay is incompatible with optimizer replacement "
                "during critic warmup."
            )
        entries = self._optimizer_parameter_entries()
        self._model_weight_ema = ModelWeightEMA(
            (parameter for _, parameter in entries),
            decay,
            parameter_names=[name for name, _ in entries],
            shadow_device="cpu",
        )
        retain_cache = bool(self._cfg.get("cuda_memory_reserve_gib", 0))
        if not retain_cache:
            torch.cuda.empty_cache()
        self._logger.info(
            "[FSDP] Initialized FP32 model EMA decay=%s local_parameter_shards=%d "
            "shadow_device=cpu retain_cuda_cache=%s",
            self._model_weight_ema.decay,
            len(entries),
            retain_cache,
        )

    @staticmethod
    def _model_weight_ema_path(checkpoint_path: str, rank: int) -> str:
        return os.path.join(
            checkpoint_path,
            "model_weight_ema",
            f"rank_{rank:05d}.pt",
        )

    def _save_model_weight_ema(self, checkpoint_path: str) -> None:
        if self._model_weight_ema is None:
            return
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        state_path = self._model_weight_ema_path(checkpoint_path, rank)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        torch.save(
            {
                "rank": rank,
                "world_size": world_size,
                "state": self._model_weight_ema.state_dict(),
            },
            state_path,
        )
        torch.distributed.barrier()

    def _load_model_weight_ema(self, checkpoint_path: str) -> None:
        ema_dir = os.path.join(checkpoint_path, "model_weight_ema")
        if self._model_weight_ema is None:
            if os.path.isdir(ema_dir):
                raise ValueError(
                    "Checkpoint contains model-weight EMA state, but "
                    "actor.model_weight_ema_decay is disabled."
                )
            return

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        state_path = self._model_weight_ema_path(checkpoint_path, rank)
        if not os.path.isfile(state_path):
            raise FileNotFoundError(
                f"Model EMA checkpoint shard is missing: {state_path}"
            )
        payload = torch.load(state_path, map_location="cpu", weights_only=True)
        if set(payload) != {"rank", "world_size", "state"}:
            raise ValueError("Model EMA rank checkpoint has an invalid schema.")
        if payload["rank"] != rank or payload["world_size"] != world_size:
            raise ValueError(
                "Model EMA distributed topology mismatch: "
                f"checkpoint rank/world_size={payload['rank']}/{payload['world_size']}, "
                f"runtime={rank}/{world_size}."
            )
        self._model_weight_ema.load_state_dict(payload["state"])
        torch.distributed.barrier()

    def _save_trainable_model_weights(self, save_path: str, step: int) -> None:
        """Save LoRA/expert trainable tensors without optimizer state."""
        if not self._cfg.fsdp_config.get("save_trainable_model_weights", False):
            return

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        trainable_param_names = self._checkpoint_trainable_param_names()
        trainable_param_name_set = set(trainable_param_names)
        if not trainable_param_names:
            raise RuntimeError(
                "save_trainable_model_weights=True but no trainable parameters were found."
            )

        ema_context = (
            self._model_weight_ema.apply_to_parameters()
            if getattr(self, "_model_weight_ema", None) is not None
            else nullcontext()
        )
        with ema_context:
            if isinstance(self.model, FSDP):
                full_state_dict = self.get_model_state_dict(
                    cpu_offload=True, full_state_dict=True
                )
                if rank == 0:
                    normalized_full_state_dict = {}
                    for name, value in full_state_dict.items():
                        normalized_name = self._normalize_fsdp_param_name(name)
                        if normalized_name not in trainable_param_name_set:
                            continue
                        if isinstance(value, DTensor):
                            value = value.full_tensor()
                        normalized_full_state_dict[normalized_name] = (
                            value.detach().cpu().contiguous().clone()
                        )
                    state_dict = {
                        name: normalized_full_state_dict[name]
                        for name in trainable_param_names
                        if name in normalized_full_state_dict
                    }
            elif rank == 0:
                state_dict = {}
                for name, param in self.model.named_parameters():
                    if not param.requires_grad or "_flat_param" in name:
                        continue
                    name = self._normalize_fsdp_param_name(name)
                    if name not in trainable_param_name_set:
                        continue
                    value = param
                    if isinstance(value, DTensor):
                        value = value.full_tensor()
                    state_dict[name] = value.detach().cpu().contiguous().clone()
            else:
                state_dict = None

        if rank == 0:
            if not state_dict:
                raise RuntimeError(
                    "save_trainable_model_weights=True but trainable parameters "
                    "were not found in the model state dict."
                )
            sd_save_path = os.path.join(save_path, "model_state_dict")
            os.makedirs(sd_save_path, exist_ok=True)
            metadata = {
                "step": step,
                "rank": rank,
                "world_size": world_size,
                "format": "trainable_weights",
                "parameter_count": len(state_dict),
            }
            configured_metadata = self._cfg.fsdp_config.get(
                "trainable_checkpoint_metadata", None
            )
            full_cfg = getattr(self, "cfg", None)
            if full_cfg is not None:
                from rlinf.utils.tabero_ppo_boundary import (
                    TABERO_PPO_DEFAULT_RESET_TRANSITION_BOUNDARY_SEMANTICS,
                    build_realworld_pirl_checkpoint_metadata,
                )

                if (
                    OmegaConf.select(
                        full_cfg, "algorithm.tabero_ppo_transition_boundary_semantics"
                    )
                    == TABERO_PPO_DEFAULT_RESET_TRANSITION_BOUNDARY_SEMANTICS
                ):
                    configured_metadata = build_realworld_pirl_checkpoint_metadata(
                        full_cfg
                    )
            if configured_metadata is not None:
                if isinstance(configured_metadata, DictConfig):
                    configured_metadata = OmegaConf.to_container(
                        configured_metadata, resolve=True
                    )
                if not isinstance(configured_metadata, Mapping):
                    raise ValueError(
                        "fsdp_config.trainable_checkpoint_metadata must be a mapping"
                    )
                if full_cfg is not None:
                    from rlinf.utils.multi_task import checkpoint_metadata, enabled

                    if enabled(full_cfg):
                        configured_metadata = checkpoint_metadata(
                            configured_metadata, full_cfg
                        )
                target_global_step = configured_metadata.get("target_global_step")
                if (
                    isinstance(target_global_step, bool)
                    or not isinstance(target_global_step, int)
                    or target_global_step <= 0
                ):
                    raise ValueError(
                        "trainable checkpoint target_global_step must be a positive integer"
                    )
                metadata = dict(configured_metadata) | metadata
                metadata["global_step"] = step
                metadata["is_final"] = step == target_global_step
            if getattr(self, "_model_weight_ema", None) is not None:
                configured_variant = metadata.get("weight_variant")
                if configured_variant not in (None, "ema"):
                    raise ValueError(
                        "EMA trainable export requires weight_variant='ema'."
                    )
                metadata.update(
                    weight_variant="ema",
                    model_weight_ema_decay=self._model_weight_ema.decay,
                    model_weight_ema_num_updates=self._model_weight_ema.num_updates,
                )
            if (
                full_cfg is not None
                and OmegaConf.select(full_cfg, "actor.model.model_type")
                == "rlt_mlp_policy"
            ):
                from rlinf.utils.rlt_action_contract import build_action_contract

                metadata["rlt_action_contract"] = build_action_contract(
                    full_cfg.actor.model.get("normalized_action_bound", 1.0),
                    full_cfg.actor.model.get("action_parameterization", "residual"),
                )
            torch.save(
                {
                    "model": state_dict,
                    "metadata": metadata,
                },
                os.path.join(sd_save_path, "trainable_weights.pt"),
            )
            self._logger.info(
                f"[FSDP] Saved {len(state_dict)} trainable tensors to "
                f"{os.path.join(sd_save_path, 'trainable_weights.pt')}"
            )
        torch.distributed.barrier()

    def load_checkpoint(self, load_path: str) -> None:
        """
        Load checkpoint from local path.

        Args:
            load_path: the directory to load checkpoint.
        """
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
            self.is_weight_offloaded = False
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)
            self.is_optimizer_offloaded = False

        self._strategy.load_checkpoint(
            self.model, self.optimizer, self.lr_scheduler, load_path
        )
        self._load_model_weight_ema(load_path)

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        """
        Save checkpoint to local path.
        Every rank will save its own model and optim shard.

        Args:
            save_path: the directory to save checkpoint.
        """
        restore_weight_offload = self.is_weight_offloaded
        restore_optimizer_offload = self.is_optimizer_offloaded

        if restore_weight_offload:
            self.load_param_and_grad(self.device)
        if restore_optimizer_offload:
            self.load_optimizer(self.device)

        self._strategy.save_checkpoint(
            self.model,
            self.optimizer,
            self.lr_scheduler,
            save_path,
            save_full_model_weights=self._cfg.fsdp_config.get(
                "save_full_model_weights", True
            ),
            checkpoint_format=self._cfg.fsdp_config.get("checkpoint_format", "dcp"),
        )
        self._save_model_weight_ema(save_path)
        self._save_trainable_model_weights(save_path, step)

        if restore_weight_offload:
            self.offload_param_and_grad()
        if restore_optimizer_offload:
            self.offload_optimizer()

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        """
        Offload FSDP parameters and gradients(options) to CPU.

        Args:
            offload_grad: whether to offload gradients.
        """
        self._strategy.offload_param_and_grad(self.model, offload_grad)
        self.is_weight_offloaded = True

    def load_param_and_grad(self, device_id: int, load_grad: bool = False) -> None:
        """
        Load FSDP parameters and gradients(options) to the specified device.

        Args:
            device_id: the target device id to load parameters and gradients.
            load_grad: whether to load gradients.
        """
        self._strategy.onload_param_and_grad(self.model, device_id, load_grad)
        self.is_weight_offloaded = False

    def offload_optimizer(self) -> None:
        """
        Offload optimizer states to CPU.
        """
        self._strategy.offload_optimizer(self.optimizer)
        self.is_optimizer_offloaded = True

    def load_optimizer(self, device_id: int) -> None:
        """
        Load optimizer states to the specified device.

        Args:
            device_id: the target device id to load optimizer states.
        """
        self._strategy.onload_optimizer(self.optimizer, device_id)
        self.is_optimizer_offloaded = False

    def optimizer_step(self) -> tuple[float, list[float]]:
        """
        Perform optimizer step using its optimizer, lr_scheduler and grad_scaler.

        Returns:
            A tuple of (grad_norm, lr_list), lr_list contains learning rates for all param groups.
        """
        self.optimizer_steps += 1
        self.grad_scaler.unscale_(self.optimizer)
        grad_norm = self._strategy.clip_grad_norm_(
            model=self.model,
        )

        if not torch.isfinite(torch.as_tensor(grad_norm)):
            self._logger.warning(
                f"[FSDP] Non-finite grad norm {grad_norm} detected. Skipping optimizer step."
            )
        else:
            self.grad_scaler.step(optimizer=self.optimizer)
            if self._model_weight_ema is not None:
                self._model_weight_ema.update()

        self.grad_scaler.update()

        if self.critic_warmup_steps > 0:
            lr_list = [0.0 for _ in self.optimizer.param_groups]
            if self.optimizer_steps >= self.critic_warmup_steps:
                self.optimizer = self.build_optimizer(model=self.model)
                self.critic_warmup_steps = 0
                self.lr_scheduler = self.build_lr_scheduler(
                    optimizer=self.optimizer,
                    optim_config=self._cfg.optim,
                )
        else:
            lr_list = [group["lr"] for group in self.optimizer.param_groups]

        return grad_norm, lr_list

    def build_lr_scheduler(
        self, optimizer: Optimizer, optim_config: DictConfig, last_epoch: int = -1
    ) -> LRScheduler:
        """
        Build the learning rate scheduler based on the configuration.
        Currently only support LambdaLR scheduler with various warmup styles.

        Args:
            optimizer (Optimizer): The optimizer for which to schedule the learning rate.
            optim_config (DictConfig): The optimizer config.
            last_epoch (int): The scheduler epoch to resume from.

        Returns:
            LRScheduler: The learning rate scheduler.
        """
        total_steps = optim_config.get("total_training_steps", 0)
        decay_steps = optim_config.get("lr_decay_steps", total_steps)
        num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
        lr_scheduler = optim_config.get("lr_scheduler", "constant")
        num_cycles = optim_config.get("num_cycles", 0.5)
        min_lr = optim_config.get("min_lr", 0.0)
        min_lr_rate = optim_config.get("min_lr_rate", None)
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        return get_lr_scheduler(
            lr_scheduler=lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
            num_decay_steps=decay_steps,
            num_cycles=num_cycles,
            min_lr=min_lr,
            min_lr_rate=min_lr_rate,
            last_epoch=last_epoch,
        )

    def build_optimizer(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        enable_critic_warmup: bool = False,
    ) -> Optimizer:
        """
        Build the optimizer based on the configuration, currently only support Adam optimizer.

        Args:
            model: The model to optimize, can be nn.Module, FSDPModule (used in FSDP2) or FSDP.
            enable_critic_warmup: Whether to enable critic warmup used for value network.

        Returns:
            Optimizer: The constructed optimizer.
        """
        betas = (self._cfg.optim.adam_beta1, self._cfg.optim.adam_beta2)
        adam_eps = self._cfg.optim.get("adam_eps", 1e-8)
        weight_decay = self._cfg.optim.get("weight_decay", 1e-2)

        params_actor = []
        params_critic = []

        if enable_critic_warmup:
            self._logger.info("[FSDP] Enable critic warmup for value head.")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.store_requires_grad_param_name.append(name)
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                        continue
                    param.requires_grad = False

        else:
            for name, param in model.named_parameters():
                if name in self.store_requires_grad_param_name:
                    param.requires_grad = True
                if param.requires_grad:
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                    else:
                        params_actor.append(param)

        param_groups = []
        if len(params_actor) > 0:
            param_groups.append(
                {
                    "params": params_actor,
                    "lr": self._cfg.optim.lr,
                    "betas": betas,
                }
            )
        if len(params_critic) > 0:
            param_groups.append(
                {
                    "params": params_critic,
                    "lr": self._cfg.optim.value_lr,
                    "betas": betas,
                }
            )

        # Fused AdamW avoids a large foreach temp buffer during warmup_optimizer_state
        # for NO_SHARD models (e.g. STEAM ensemble SFT). It is unsafe with sharded
        # FSDP params + grad_scaler.step() and can fail at runtime with:
        # "output with shape [] doesn't match the broadcast shape [1]".
        all_params = [p for group in param_groups for p in group["params"]]
        use_fused_adamw = (
            self._cfg.fsdp_config.get("sharding_strategy", "full_shard") == "no_shard"
            and Worker.torch_device_type == "cuda"
            and Worker.torch_platform.is_available()
            and not any(p.dim() == 0 for p in all_params)
        )
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                eps=adam_eps,
                weight_decay=weight_decay,
                fused=use_fused_adamw,
            )
        except (RuntimeError, TypeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                eps=adam_eps,
                weight_decay=weight_decay,
            )

        # run optimizer empty step to initialize optimizer.state
        # to avoid KeyError during get_state_dict/set_state_dict
        # in save/load_checkpoint calls
        warmup_optimizer_state(optimizer)
        return optimizer

    def build_optimizers(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        main_optim_config: DictConfig,
        param_filters: dict[str, list[str]],
        filtered_optim_config: dict[str, DictConfig],
    ):
        main_betas = (
            main_optim_config.get("adam_beta1", 0.9),
            main_optim_config.get("adam_beta2", 0.999),
        )
        main_adam_eps = main_optim_config.get("adam_eps", 1e-8)
        main_lr = main_optim_config.lr

        filtered_optim_batas_map = {}
        filtered_optim_adam_eps_map = {}
        filtered_optim_lr_map = {}
        for key, config in filtered_optim_config.items():
            filtered_optim_batas_map[key] = (
                config.get("adam_beta1", 0.9),
                config.get("adam_beta2", 0.999),
            )
            filtered_optim_adam_eps_map[key] = config.get("adam_eps", 1e-8)
            filtered_optim_lr_map[key] = config.lr

        main_optim_params = []

        filtered_params_dict = {}
        for key in param_filters.keys():
            filtered_params_dict[key] = []

        # ISSUE: currently the net weight still bind with the actor.
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_matched = False
            for key, filters in param_filters.items():
                for f in filters:
                    if f in name:
                        filtered_params_dict[key].append(param)
                        is_matched = True
                        break
                if is_matched:
                    break

            if is_matched:
                continue

            main_optim_params.append(param)

        assert len(main_optim_params) > 0
        main_optimizer = torch.optim.Adam(
            [
                {
                    "params": main_optim_params,
                    "lr": main_lr,
                    "betas": main_betas,
                    "eps": main_adam_eps,
                },
            ]
        )
        optimizers = [main_optimizer]

        for key, params in filtered_params_dict.items():
            assert len(params) > 0, (
                f"optimer {key=} is not match any params, with {param_filters[key]=}"
            )
        for key, params in filtered_params_dict.items():
            optimizers.append(
                torch.optim.Adam(
                    [
                        {
                            "params": params,
                            "lr": filtered_optim_lr_map[key],
                            "betas": filtered_optim_batas_map[key],
                            "eps": filtered_optim_adam_eps_map[key],
                        },
                    ]
                )
            )
        return optimizers

    def build_grad_scaler(self, enabled: bool, **kwargs) -> ShardedGradScaler:
        """
        Build the gradient scaler based on the configuration.

        Args:
            enabled (bool): Whether to enable gradient scaling.
            kwargs: Optional parameters for ShardedGradScaler.

        Returns:
            ShardedGradScaler: The gradient scaler.
        """
        return ShardedGradScaler(enabled=enabled, **kwargs)

    def before_micro_batch(
        self, model: Union[FSDP, FSDPModule], is_last_micro_batch: bool
    ) -> ContextManager:
        """
            Setup context manager before processing a micro-batch.
            This is used to control gradient synchronization behavior.
            Depending on the specific FSDP strategy being used, if using
            FSDP, it will return model.no_sync() for non-last micro-batches to
            avoid gradient synchronization, and nullcontext() for the last
            micro-batch to ensure gradients are synchronized and updated.
            If using FSDP2, it will set requires_gradient_sync flag
            on the model accordingly.

        Args:
            model: The FSDP or FSDPModule model.
            is_last_micro_batch: A boolean indicating if this is the last micro-batch.

        Returns:
            A context manager for the micro-batch processing.
        """
        return self._strategy.before_micro_batch(
            model=model, is_last_micro_batch=is_last_micro_batch
        )

    def divide_model_to_bucket(self, state_dict, agent_and_has_visual=False):
        bucket_capacity = self.bucket_capacity
        model_bucket_list = []
        current_capacity = 0
        model_bucket = {}
        for key, val in state_dict.items():
            name = key
            if "_extra_state" in name:
                continue
            if agent_and_has_visual:
                # for agent, we use sglang backend so the name mapping is needed
                if name.startswith("model.language_model."):
                    name = "model." + name[21:]

            model_bucket[name] = val
            if isinstance(val, DTensor):
                current_capacity += (
                    val.numel()
                    * val.element_size()
                    * torch.distributed.get_world_size()
                )
            else:
                current_capacity += val.numel() * val.element_size()

            if current_capacity >= bucket_capacity:
                model_bucket_list.append(model_bucket)
                current_capacity = 0
                model_bucket = {}

        if len(model_bucket) > 0:
            model_bucket_list.append(model_bucket)
        return model_bucket_list
