"""Shared runtime configuration and DataLoader options."""
from __future__ import annotations

from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from pydantic import BaseModel, ConfigDict, Field


class RuntimeSettings(BaseModel):
    """Execution settings shared by Node2Vec, GNN and diffusion training.

    These settings control device selection, precision and data loading,
    independently of model hyperparameters and training objectives.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["fp32"] = "fp32"
    num_workers: int = Field(default=4, ge=0)
    prefetch_factor: int = Field(default=2, ge=1)
    persistent_workers: bool = True
    pin_memory: bool = True


def dataloader_options(
    num_workers: int,
    prefetch_factor: int,
    persistent_workers: bool,
    pin_memory: bool,
) -> dict[str, int | bool]:
    """Return DataLoader options supported by the selected worker count.

    Prefetching and persistent workers are only supported when worker
    processes are enabled. Pinning is independent of worker count. The
    caller decides whether pinning is appropriate for its source tensors
    and training device.
    """
    options: dict[str, int | bool] = {"num_workers": num_workers, "pin_memory": pin_memory}
    if num_workers > 0:
        options["prefetch_factor"] = prefetch_factor
        options["persistent_workers"] = persistent_workers
    return options


def resolve_device(selection: str) -> torch.device:
    """Resolve the configured device and fail if requested CUDA is missing."""
    import torch

    if selection == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if selection == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("runtime.device=cuda requires an available CUDA GPU.")
        return torch.device("cuda")
    if selection == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported runtime device: {selection!r}")

