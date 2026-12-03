"""Standard PyTorch dataset and batching for the fixed Node2Vec walk corpus."""
import torch
from torch import Tensor
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from urban_syn.runtime import RuntimeSettings, dataloader_options

from .config import Node2VecSettings


def place_walk_corpus(walks: Tensor, device: torch.device, num_workers: int) -> Tensor:
    """Choose a safe storage device for the fixed int32 walk corpus.

    Multiprocess DataLoader workers read CPU tensors only. With no workers,
    a CUDA corpus is allowed if it fits within 30 percent of available GPU
    memory, preserving the existing single-process optimization. Otherwise
    batches are transferred from CPU during training.
    """
    if device.type == "cuda" and num_workers == 0:
        free, total = torch.cuda.mem_get_info(device)
        if walks.numel() * walks.element_size() < 0.3 * min(free, total):
            return walks.to(device)
    return walks.cpu()


def make_walk_dataloader(
    walks: Tensor,
    settings: Node2VecSettings,
    runtime: RuntimeSettings,
    device: torch.device | str,
) -> DataLoader:
    """Batch the same precomputed walks in a fresh random order each epoch.

    Parameters
    ----------
    walks : Tensor
        Complete int32 walk corpus of shape [num_walks, walk_length].
    settings : Node2VecSettings
        Learning batch size and shuffle seed.
    runtime : RuntimeSettings
        Worker count, prefetch depth, persistence and memory pinning.
    device : torch.device or str
        Device used for skip-gram training.

    Returns
    -------
    DataLoader
        Loader yielding single-element batches containing a tensor of shape
        [batch_walks, walk_length]. Every walk is visited once per epoch,
        including a final smaller batch when needed.

    Notes
    -----
    The shuffle generator is separate from the DataLoader worker generator
    and the training random state. Worker count and prefetch depth therefore
    do not change the batch order. Workers only load and collate walks;
    context and negative sampling remain on the training device.
    """
    device = torch.device(device)
    corpus = place_walk_corpus(walks, device, runtime.num_workers)
    dataset = TensorDataset(corpus)
    sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(settings.seed))
    pin_memory = runtime.pin_memory and corpus.device.type == "cpu" and device.type == "cuda"
    options = dataloader_options(
        runtime.num_workers,
        runtime.prefetch_factor,
        runtime.persistent_workers,
        pin_memory,
    )
    return DataLoader(
        dataset,
        batch_size=settings.batch_walks,
        sampler=sampler,
        generator=torch.Generator().manual_seed(settings.seed),
        **options,
    )
