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

import logging
import os
import shutil
from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from rlinf.data.utils import forward_set_epoch
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models import get_model
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.cuda_memory_reservation import CudaMemoryReservation
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import clear_memory, get_rng_state, set_rng_state


class FSDPSftWorker(FSDPModelManager, Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = torch.cuda.current_device()

        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # set the global batch size, micro batch size, eval batch size and gradient accumulation
        self.global_batch_size = self.cfg.actor.global_batch_size
        self.micro_batch_size = self.cfg.actor.micro_batch_size
        self.eval_batch_size = self.cfg.actor.get("eval_batch_size", 1)

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        # if train_data_paths is not set, the code will just eval the model
        if self.cfg.data.get("train_data_paths") is None:
            logging.warning("train_data_paths is not set, will just eval the model")
            assert self.cfg.data.get("val_data_paths") is not None, (
                "train_data_paths is not set, val_data_paths must be set"
            )
            self.data_loader = None
            self.data_iter = None
        else:
            self.data_loader, self.data_config = self.build_dataloader(
                self.cfg.data.train_data_paths, eval_dataset=False
            )
            self.data_iter = iter(self.data_loader)

        if self.cfg.data.get("val_data_paths") is not None:
            self.eval_data_loader, self.eval_data_config = self.build_dataloader(
                self.cfg.data.val_data_paths, eval_dataset=True
            )
        else:
            self.eval_data_loader = None

        self.global_step = 0
        self._cuda_memory_reservation = None
        self._cuda_memory_warmed = False
        # set the dataloader epoch and data iter offset
        self._data_epoch = 0
        self._data_iter_offset = 0

    def init_worker(self):
        self.setup_model_and_optimizer()

        reserve_gib = self.cfg.actor.get("cuda_memory_reserve_gib", 0)
        if reserve_gib:
            if self.cfg.actor.get("enable_offload", False):
                raise ValueError(
                    "CUDA memory reservation is incompatible with SFT offload."
                )
            self._cuda_memory_reservation = CudaMemoryReservation(reserve_gib)
            self._cuda_memory_reservation.begin_warmup()

        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

    def model_provider_func(self):
        model = get_model(self.cfg.actor.model)
        if model is not None:
            return model
        return super().model_provider_func()

    def set_global_step(self, global_step):
        self.global_step = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def get_max_steps_per_epoch(self):
        if self.data_loader is not None:
            return max(1, len(self.data_loader) // self.gradient_accumulation)
        return 0

    def run_eval(self):
        assert self.eval_data_loader is not None, "eval_data_loader is not set"

        # reset the eval_data_iter
        eval_data_iter = iter(self.eval_data_loader)

        with self.worker_timer():
            eval_step = len(eval_data_iter)
            eval_pbar = tqdm(
                initial=0,
                total=eval_step,
                desc="Evaluate Step",
                dynamic_ncols=True,
            )
            self.model.eval()
            total = eval_step * self.eval_batch_size
            correct = 0

            # get the next batch
            for _ in range(eval_step):
                correct += self.get_eval_model_output(next(eval_data_iter))
                eval_pbar.update(1)

            metrics = {
                "eval_accuracy": float(correct / max(1, total)),
            }
            metrics = all_reduce_dict(metrics, op=torch.distributed.ReduceOp.AVG)
            return metrics

    def run_training(self):
        with self.worker_timer():
            self.model.train()

            metrics = {}

            for idx in range(self.gradient_accumulation):
                # set the gradient accumulation backward_ctx
                backward_ctx = self.before_micro_batch(
                    self.model,
                    is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                )

                try:
                    batch = next(self.data_iter)
                    self._data_iter_offset += 1
                except StopIteration:
                    self._data_epoch += 1
                    logging.info(
                        f"[INFO] data_iter exhausted, reset iterator self._data_epoch {self._data_epoch}"
                    )
                    forward_set_epoch(self.data_loader, self._data_epoch)
                    self.data_iter = iter(self.data_loader)
                    batch = next(self.data_iter)
                    self._data_iter_offset = 1

                if (
                    self._cuda_memory_reservation is not None
                    and not self._cuda_memory_warmed
                ):
                    rng_state = get_rng_state()
                    warmup_loss, _ = self.get_train_model_output(batch)
                    warmup_value = warmup_loss.detach().item()
                    with self.before_micro_batch(self.model, is_last_micro_batch=True):
                        self.grad_scaler.scale(warmup_loss).backward()
                    self.optimizer.zero_grad(set_to_none=True)
                    del warmup_loss
                    # DCP also allocates staging buffers while writing. Exercise
                    # the complete save path before fixing the retained cache.
                    self._cuda_memory_reservation.begin_warmup()
                    warmup_path = os.path.join(
                        self.cfg.runner.logger.log_path, ".cuda_cache_warmup"
                    )
                    FSDPModelManager.save_checkpoint(
                        self, warmup_path, step=self.global_step
                    )
                    torch.distributed.barrier()
                    if self._rank == 0:
                        shutil.rmtree(warmup_path)
                    torch.distributed.barrier()
                    # Saving changes FSDP's parameter views. Warm the subsequent
                    # training path as well before measuring the retained cache.
                    set_rng_state(rng_state)
                    warmup_loss, _ = self.get_train_model_output(batch)
                    warmup_value = warmup_loss.detach().item()
                    with self.before_micro_batch(self.model, is_last_micro_batch=True):
                        self.grad_scaler.scale(warmup_loss).backward()
                    self.optimizer.zero_grad(set_to_none=True)
                    del warmup_loss
                    set_rng_state(rng_state)
                    self._cuda_memory_reservation.reserve()
                    self._cuda_memory_warmed = True
                    self._logger.info(
                        "CUDA reservation after training/checkpoint warmup; "
                        "no optimizer/EMA update, RNG restored: %s",
                        self._cuda_memory_reservation.metrics(),
                    )
                    loss, step_metrics = self.get_train_model_output(batch)
                    self._logger.info(
                        "CUDA warmup loss replay: warmup=%.10g training=%.10g difference=%.10g",
                        warmup_value,
                        loss.detach().item(),
                        abs(warmup_value - loss.detach().item()),
                    )
                else:
                    loss, step_metrics = self.get_train_model_output(batch)
                append_to_dict(metrics, step_metrics)

                loss = loss / self.gradient_accumulation
                with backward_ctx:
                    self.grad_scaler.scale(loss).backward()

            # in one step do the optimizer step
            grad_norm, lr_list = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)

            self.lr_scheduler.step()
            lr_value = self.optimizer.param_groups[0]["lr"]
            grad_norm_value = (
                float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm
            )
            append_to_dict(
                metrics,
                {
                    "learning_rate": lr_value,
                    "grad_norm": grad_norm_value,
                },
            )

            if self.global_step > 0 and self.global_step % 1000 == 0:
                clear_memory()

            train_metrics = {key: np.mean(value) for key, value in metrics.items()}
            train_metrics = all_reduce_dict(
                train_metrics, op=torch.distributed.ReduceOp.AVG
            )

            if self._cuda_memory_reservation is not None:
                train_metrics.update(
                    {
                        f"{key}_rank{self._rank}": value
                        for key, value in self._cuda_memory_reservation.metrics().items()
                    }
                )

            return train_metrics

    @abstractmethod
    def build_dataloader(self):
        raise NotImplementedError

    @abstractmethod
    def get_train_model_output(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_eval_model_output(self, batch: dict[str, Any]):
        raise NotImplementedError
