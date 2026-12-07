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

"""Retain a worker's warmed CUDA allocator cache for subsequent training."""

import torch

_cache_reserved = False


def cuda_cache_reserved() -> bool:
    return _cache_reserved


class CudaMemoryReservation:
    def __init__(self, target_gib: float):
        if target_gib <= 0:
            raise ValueError("CUDA memory reservation must be positive.")
        if torch.cuda.memory.get_allocator_backend() != "native":
            raise ValueError("CUDA memory reservation requires the native allocator.")
        self.target_bytes = int(target_gib * 2**30)
        self.warmup_peak_bytes = 0

    def begin_warmup(self) -> None:
        global _cache_reserved
        _cache_reserved = True

    def reserve(self) -> None:
        global _cache_reserved
        torch.cuda.synchronize()
        reserved = torch.cuda.memory_reserved()
        free, _ = torch.cuda.mem_get_info()
        if free + reserved < self.target_bytes + 2**31:
            raise RuntimeError(
                "CUDA reservation requires the target cache plus 2 GiB headroom; "
                f"available={(free + reserved) / 2**30:.2f} GiB, "
                f"target={self.target_bytes / 2**30:.2f} GiB."
            )
        self.warmup_peak_bytes = torch.cuda.max_memory_allocated()
        # Warmup has already populated the FSDP communication streams. Hold
        # chunks temporarily to consume cached default-stream blocks and grow
        # only the remaining gap; never add the target on top of model memory.
        blocks = []
        while torch.cuda.memory_reserved() < self.target_bytes:
            blocks.append(torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda"))
        blocks.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _cache_reserved = True

    def metrics(self) -> dict[str, float]:
        return {
            "memory_reserved_gib": torch.cuda.memory_reserved() / 2**30,
            "memory_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "memory_used_gib": torch.cuda.memory_allocated() / 2**30,
            "memory_peak_used_gib": max(
                self.warmup_peak_bytes, torch.cuda.max_memory_allocated()
            )
            / 2**30,
            "memory_free_gib": torch.cuda.mem_get_info()[0] / 2**30,
        }
