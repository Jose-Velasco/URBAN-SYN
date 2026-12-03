"""Shared road encoding for diffusion and link-prediction models."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from torch_geometric.data import Data


def encode_road_graph(encoder: nn.Module, graph: Data) -> Tensor:
    """Compute one GNN embedding per road and preserve isolated-road zeros.

    Parameters
    ----------
    encoder : nn.Module
        Road encoder accepting node features, directed edges and edge features.
    graph : Data
        Selected graph on the encoder device. Reduced UTGraph carries the
        original Boolean isolation mask, even after link-prediction splitting.
        Physical graphs do not carry a mask.

    Returns
    -------
    Tensor
        Road embeddings [N, D] in graph node order. Masked rows are zero
        and contribute no gradients through those output rows. Other rows
        remain differentiable. No padding row is added here.
    """
    embeddings = encoder(graph.x, graph.edge_index, getattr(graph, "edge_attr", None))
    mask = getattr(graph, "isolated_node_mask", None)
    if mask is None:
        return embeddings
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool or mask.shape != (embeddings.size(0),):
        raise ValueError("isolated_node_mask must be a Boolean tensor with one entry per road.")
    if mask.device != embeddings.device:
        raise ValueError("isolated_node_mask and road embeddings must be on the same device.")
    return embeddings.masked_fill(mask.unsqueeze(-1), 0.0)
