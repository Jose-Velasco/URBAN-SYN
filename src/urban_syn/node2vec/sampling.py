"""Weighted directed walks and skip-gram sampling for Reduced UTGraph."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .validation import validate_walk_bias, validate_walk_graph


class WeightedRandomWalkSampler:
    """Generate directed walks with probability proportional to transition count.

    Parameters
    ----------
    edge_index : Tensor
        Directed edges [2, E] using zero-based PyG node indices.
    edge_weight : Tensor
        Positive transition counts aligned with edge_index, [E] or [E, 1].
    num_nodes : int
        Number of roads, including roads without observed transitions.
    p, q : float
        Node2Vec walk bias parameters. Both must be 1.0.
    include_self_loops : bool
        Whether same-road transitions participate in walks. Off by default.

    Notes
    -----
    Outgoing neighbors and cumulative weights are stored in CSR-style arrays
    on CPU. The input PyG graph is not modified. Walks stop at dead ends and
    use -1 for the remaining positions.
    """

    def __init__(self, edge_index: Tensor, edge_weight: Tensor, num_nodes: int,
                 p: float = 1.0, q: float = 1.0, include_self_loops: bool = False) -> None:
        validate_walk_bias(p, q)
        validate_walk_graph(edge_index, edge_weight, num_nodes)
        self.num_nodes = num_nodes
        sources, targets = edge_index.detach().cpu().numpy()
        weights = edge_weight.detach().cpu().double().reshape(-1).numpy()
        if not include_self_loops:
            keep = sources != targets
            sources, targets, weights = sources[keep], targets[keep], weights[keep]

        order = np.lexsort((targets, sources))
        sources, self.targets, weights = sources[order], targets[order], weights[order]
        degrees = np.bincount(sources, minlength=num_nodes)
        self.rowptr = np.concatenate(([0], degrees.cumsum()))
        self.cumulative_weights = np.cumsum(weights, dtype=np.float64)
        self.row_weights = np.bincount(sources, weights=weights, minlength=num_nodes)
        self.row_bases = np.concatenate(([0.0], self.cumulative_weights))[self.rowptr[:-1]]

    def sample(self, start_nodes: Tensor, walk_length: int, rng: np.random.Generator) -> Tensor:
        """Return CPU int32 walks [B, walk_length], including the starting road.

        Each row starts at the corresponding index in start_nodes. After a
        road with no outgoing edges, remaining positions are -1. The supplied
        NumPy generator controls all weighted choices.
        """
        current = start_nodes.detach().cpu().long().numpy().reshape(-1)
        walks = np.full((current.size, walk_length), -1, dtype=np.int32)
        walks[:, 0] = current
        for step in range(1, walk_length):
            alive = np.flatnonzero((current >= 0) & (self.row_weights[np.maximum(current, 0)] > 0))
            if not alive.size:
                break
            roads = current[alive]
            draws = self.row_bases[roads] + rng.random(alive.size) * self.row_weights[roads]
            positions = np.searchsorted(self.cumulative_weights, draws, side="right")
            positions = np.clip(positions, self.rowptr[roads], self.rowptr[roads + 1] - 1)
            current = np.full_like(current, -1)
            current[alive] = self.targets[positions]
            walks[:, step] = current
        return torch.from_numpy(walks)

    def sample_all(self, walks_per_node: int, walk_length: int, rng: np.random.Generator) -> Tensor:
        """Generate the complete walk corpus once, starting equally from every road.

        The row order matches the baseline: row i starts at road i % num_nodes.
        Even roads with no outgoing transitions contribute their starting visit
        to the frequency distribution used for negative sampling.
        """
        starts = torch.arange(self.num_nodes).repeat(walks_per_node)
        return self.sample(starts, walk_length, rng)


def count_walk_visits(walks: Tensor, num_nodes: int) -> Tensor:
    """Count all real road visits in a CPU walk corpus, ignoring -1.

    Counts are accumulated in bounded chunks to avoid copying all valid visits
    into a second large array. Returns int64 counts in PyG node order.
    """
    counts = np.zeros(num_nodes, dtype=np.int64)
    for chunk in walks.split(65_536):
        values = chunk.numpy()
        counts += np.bincount(values[values >= 0], minlength=num_nodes)
    return torch.from_numpy(counts)


def build_negative_distribution(visit_counts: Tensor, exponent: float, device: torch.device | str) -> Tensor:
    """Normalize visit counts raised to exponent into negative-road probabilities.

    With exponent=0.75 this reproduces the baseline's Word2Vec distribution.
    The distribution is computed once from the fixed corpus, not from edge
    degrees or a single mini-batch. Exponent 0 gives uniform sampling over
    roads with at least one visit (all roads in the complete corpus).
    """
    weights = visit_counts.double().pow(exponent)
    weights.masked_fill_(visit_counts == 0, 0.0)
    noise = weights.to(device=device, dtype=torch.float32)
    total = noise.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("Negative sampling requires finite, positive total visit weight.")
    return noise / total


def sample_positive_pairs(walks: Tensor, context_size: int) -> tuple[Tensor, Tensor]:
    """Sample directed center/context pairs with random bidirectional windows.

    Each walk position independently draws a radius from 1 to context_size.
    Both earlier and later roads within that radius are contexts, provided
    both road IDs are valid. A -1 sentinel never enters the returned pairs.
    Returns two equally sized long tensors on the input device.
    """
    walks = walks.long()
    reach = torch.randint(1, context_size + 1, walks.shape, device=walks.device)
    centers, contexts = [], []
    for distance in range(1, min(context_size, walks.size(1) - 1) + 1):
        left, right = walks[:, :-distance], walks[:, distance:]
        valid = (left >= 0) & (right >= 0)
        forward = valid & (reach[:, :-distance] >= distance)
        backward = valid & (reach[:, distance:] >= distance)
        centers.extend((left[forward], right[backward]))
        contexts.extend((right[forward], left[backward]))
    if not centers:
        empty = walks.new_empty(0)
        return empty, empty.clone()
    return torch.cat(centers), torch.cat(contexts)


def sample_negative_roads(noise: Tensor, num_pairs: int, num_negative_samples: int) -> Tensor:
    """Draw K independent negative roads per positive pair, with replacement.

    Returns [num_pairs, K] indices on the same device as noise. Matching the
    baseline, no positives or duplicate draws are filtered out.
    """
    return torch.multinomial(noise, num_pairs * num_negative_samples, replacement=True).view(
        num_pairs, num_negative_samples
    )
