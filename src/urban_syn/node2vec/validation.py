"""Validate weighted walk inputs and saved road embeddings at their boundaries."""
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from torch_geometric.data import Data


def validate_walk_graph(edge_index: Tensor, edge_weight: Tensor, num_nodes: int) -> None:
    """Check directed node indices and positive, aligned transition weights."""
    if not 1 <= num_nodes <= 2**31:
        raise ValueError("num_nodes must be positive and fit zero-based int32 walk indices.")
    if edge_index.ndim != 2 or edge_index.size(0) != 2 or edge_index.dtype != torch.long:
        raise ValueError("edge_index must be a long tensor of shape [2, E].")
    if edge_weight.shape not in ((edge_index.size(1),), (edge_index.size(1), 1)):
        raise ValueError("edge_weight must have shape [E] or [E, 1].")
    if edge_index.numel() and ((edge_index < 0).any() or (edge_index >= num_nodes).any()):
        raise ValueError("edge_index contains node indices outside the graph.")
    if not torch.isfinite(edge_weight).all() or (edge_weight <= 0).any():
        raise ValueError("Transition weights must be finite and strictly positive.")


def validate_walk_bias(p: float, q: float) -> None:
    """Reject second-order walk parameters rather than silently ignoring them."""
    if p != 1.0 or q != 1.0:
        raise ValueError("Weighted Node2Vec only supports p=q=1.")


def validate_road_graph(graph: "Data") -> None:
    """Check the required attributes of a Phase 1 Reduced UTGraph."""
    num_nodes = graph.num_nodes
    if num_nodes is None or num_nodes < 1:
        raise ValueError("Reduced UTGraph must contain at least one road.")
    ids = getattr(graph, "edge_id", None)
    mask = getattr(graph, "isolated_node_mask", None)
    if not isinstance(ids, Tensor) or ids.shape != (num_nodes,) or ids.dtype != torch.long:
        raise ValueError("graph.edge_id must contain one long road ID per node.")
    if (ids < 0).any() or ids.unique().numel() != num_nodes:
        raise ValueError("graph.edge_id must contain unique, nonnegative road IDs.")
    if not isinstance(mask, Tensor) or mask.shape != (num_nodes,) or mask.dtype != torch.bool:
        raise ValueError("graph.isolated_node_mask must be a Boolean tensor of shape [N].")
    if not isinstance(getattr(graph, "edge_transition_count", None), Tensor):
        raise ValueError("Reduced UTGraph requires graph.edge_transition_count.")
    if not isinstance(getattr(graph, "edge_index", None), Tensor):
        raise ValueError("Reduced UTGraph requires graph.edge_index.")
    validate_walk_graph(graph.edge_index, graph.edge_transition_count, num_nodes)
    from urban_syn.graph.utgraph_builder import build_isolation_mask
    expected = build_isolation_mask(graph.edge_index, num_nodes)
    if not torch.equal(mask.to(expected.device), expected):
        raise ValueError("graph.isolated_node_mask does not match its different-road transitions.")


def validate_embeddings(embeddings: Tensor, graph: "Data", embedding_dim: int) -> None:
    """Check saved embedding dimensions, values and the isolated-road policy."""
    if embeddings.shape != (graph.num_nodes, embedding_dim) or embeddings.dtype != torch.float32:
        raise ValueError("Saved Node2Vec embeddings have an incompatible shape or dtype.")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Saved Node2Vec embeddings contain non-finite values.")
    if torch.count_nonzero(embeddings[graph.isolated_node_mask.to(embeddings.device)]):
        raise ValueError("Roads without transitions to or from another road must have zero embeddings.")
