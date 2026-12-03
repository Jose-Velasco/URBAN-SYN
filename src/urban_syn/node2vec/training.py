"""One-time Node2Vec pretraining using a fixed walk corpus and skip-gram."""
from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import SparseAdam
from torch.utils.data import DataLoader

from urban_syn.runtime import RuntimeSettings

from .artifacts import load_node2vec_embeddings, save_node2vec_embeddings
from .config import Node2VecSettings
from .data import make_walk_dataloader
from .model import WeightedNode2Vec
from .sampling import (
    WeightedRandomWalkSampler, build_negative_distribution, count_walk_visits,
    sample_negative_roads, sample_positive_pairs,
)
from .validation import validate_embeddings, validate_road_graph

if TYPE_CHECKING:
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)


def train_epoch(model: WeightedNode2Vec, loader: DataLoader, noise: Tensor,
                optimizer: SparseAdam, settings: Node2VecSettings,
                device: torch.device) -> tuple[float, int]:
    """Shuffle the fixed walk corpus and train for one pass.

    Each mini-batch draws fresh random context radii and negative roads.
    Returns pair-weighted mean loss and the number of positive pairs.
    Walks that cannot produce a pair are skipped without an optimizer update.
    """
    model.train()
    total_loss, total_pairs = 0.0, 0
    num_batches = len(loader)
    for step, (batch,) in enumerate(loader, start=1):
        batch = batch.to(device=device, dtype=torch.long, non_blocking=loader.pin_memory)
        centers, contexts = sample_positive_pairs(batch, settings.context_size)
        num_pairs = centers.numel()
        if not num_pairs:
            continue
        negatives = sample_negative_roads(noise, num_pairs, settings.num_negative_samples)
        optimizer.zero_grad()
        loss = model.loss(centers, contexts, negatives)
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise FloatingPointError("Node2Vec training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        total_loss += loss_value * num_pairs
        total_pairs += num_pairs
        if step % max(1, num_batches // 10) == 0 or step == num_batches:
            logger.info("Node2Vec batch %d/%d: loss=%.6f, pairs=%d",
                        step, num_batches, total_loss / total_pairs, total_pairs)
    if not total_pairs:
        raise RuntimeError("Node2Vec training did not produce any valid road pairs.")
    return total_loss / total_pairs, total_pairs


def embedding_similarity(embeddings: Tensor, edge_index: Tensor, isolated_mask: Tensor,
                         seed: int, sample_size: int = 10_000) -> dict[str, float]:
    """Compare cosine similarity for connected and randomly selected road pairs.

    Same-road edges and isolated roads are excluded. Sampling is performed on
    CPU with a local random generator, independent of the training stream.
    These are descriptive checks, not held-out link-prediction metrics.
    """
    edges = edge_index.detach().cpu()
    mask = isolated_mask.detach().cpu()
    edges = edges[:, (edges[0] != edges[1]) & ~mask[edges[0]] & ~mask[edges[1]]]
    active = (~mask).nonzero(as_tuple=True)[0]
    if edges.size(1) == 0 or active.numel() < 2:
        return {}
    generator = torch.Generator().manual_seed(seed)
    selected = edges[:, torch.randperm(edges.size(1), generator=generator)[:sample_size]]
    # Sample distinct roads without rejection loops.
    first = torch.randint(active.numel(), (selected.size(1),), generator=generator)
    second = torch.randint(active.numel() - 1, (selected.size(1),), generator=generator)
    second += (second >= first).long()
    vectors = embeddings.detach().cpu()
    return {
        "connected_cosine": F.cosine_similarity(vectors[selected[0]], vectors[selected[1]]).mean().item(),
        "random_cosine": F.cosine_similarity(vectors[active[first]], vectors[active[second]]).mean().item(),
    }


def train_skipgram(walks: Tensor, noise: Tensor, num_nodes: int,
                   settings: Node2VecSettings, runtime: RuntimeSettings,
                   device: torch.device) -> Tensor:
    """Optimize the two embedding tables and return detached center vectors.

    Preserve the caller's CPU and selected CUDA random states. Random windows,
    negatives and epoch shuffles are reproducible for a fixed training setup.
    """
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(settings.seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(settings.seed)
        model = WeightedNode2Vec(num_nodes, settings.embedding_dim, device)
        optimizer = SparseAdam(model.parameters(), lr=settings.learning_rate)
        loader = make_walk_dataloader(walks, settings, runtime, device)
        logger.info("Node2Vec DataLoader: corpus=%s, batch_walks=%d, workers=%d, "
                    "prefetch_factor=%s, persistent_workers=%s, pin_memory=%s",
                    loader.dataset.tensors[0].device, settings.batch_walks, loader.num_workers,
                    loader.prefetch_factor, loader.persistent_workers, loader.pin_memory)
        for epoch in range(1, settings.epochs + 1):
            started = perf_counter()
            loss, pairs = train_epoch(model, loader, noise, optimizer, settings, device)
            logger.info("Node2Vec epoch %d/%d: loss=%.6f, pairs=%d, seconds=%.2f",
                        epoch, settings.epochs, loss, pairs, perf_counter() - started)
        return model().detach().cpu().clone()


def pretrain_node2vec(
    graph: Data,
    settings: Node2VecSettings,
    runtime: RuntimeSettings,
    device: torch.device | str,
) -> Tensor:
    """Learn frozen Node2Vec features from the complete training-derived UTGraph.

    Parameters
    ----------
    graph : Data
        Phase 1 graph with original road IDs, directed edges, transition counts
        and isolated_node_mask. The input graph is not modified.
    settings : Node2VecSettings
        Walk, skip-gram, and optimizer settings.
    runtime : RuntimeSettings
        Shared runtime settings controlling DataLoader execution.
    device : torch.device or str
        CPU or CUDA device used for embedding optimization. Random walks are
        generated on CPU once and reused across every epoch.

    Returns
    -------
    Tensor
        Detached CPU float32 center embeddings [N, embedding_dim]. Roads with
        no training transitions to or from another road have zero embeddings.
    """
    validate_road_graph(graph)
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Node2Vec training supports CPU or CUDA devices.")
    started = perf_counter()
    mask = graph.isolated_node_mask.cpu()
    if mask.all():
        logger.warning("No different-road transitions; returning all-zero road embeddings.")
        return torch.zeros((graph.num_nodes, settings.embedding_dim), dtype=torch.float32)

    sampler = WeightedRandomWalkSampler(graph.edge_index, graph.edge_transition_count,
                                        graph.num_nodes, settings.p, settings.q)
    logger.info("Node2Vec: %d roads, %d walk edges, device=%s, settings=%s",
                graph.num_nodes, sampler.targets.size, device, settings.model_dump())
    walks = sampler.sample_all(settings.walks_per_node, settings.walk_length,
                               np.random.default_rng(settings.seed))
    visit_counts = count_walk_visits(walks, graph.num_nodes)
    logger.info("Node2Vec corpus: %d walks x %d roads, %d valid visits, %.2f GB, seconds=%.2f",
                len(walks), walks.size(1), int(visit_counts.sum()),
                walks.numel() * walks.element_size() / 1e9, perf_counter() - started)
    noise = build_negative_distribution(visit_counts, settings.negative_sampling_exponent, device)
    embeddings = train_skipgram(walks, noise, graph.num_nodes, settings, runtime, device)
    embeddings[mask] = 0.0
    validate_embeddings(embeddings, graph, settings.embedding_dim)
    logger.info("Node2Vec finished: shape=%s, zero rows=%d, seconds=%.2f, similarity=%s",
                tuple(embeddings.shape), int((embeddings == 0).all(dim=1).sum()),
                perf_counter() - started,
                embedding_similarity(embeddings, graph.edge_index, mask, settings.seed))
    return embeddings


def prepare_node2vec_embeddings(
    graph: Data,
    settings: Node2VecSettings,
    path: str | Path,
    runtime: RuntimeSettings,
    device: torch.device | str,
) -> Tensor:
    """Load a matching saved file or train and save embeddings if it is absent.

    Runtime settings and the resolved device are used only when training
    is required. Existing incompatible files raise an error rather than
    silently retraining or overwriting them. Phase 3 will resolve versioned
    cache paths and prevent multiple SLURM jobs from preparing the same file
    simultaneously.
    """
    path = Path(path)
    if path.exists():
        logger.info("Loading saved Node2Vec embeddings: %s", path)
        return load_node2vec_embeddings(path, graph, settings)
    embeddings = pretrain_node2vec(graph, settings, runtime, device)
    save_node2vec_embeddings(path, graph, embeddings, settings)
    logger.info("Saved frozen Node2Vec embeddings: %s", path)
    return embeddings
