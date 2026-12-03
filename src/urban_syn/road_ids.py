"""Shared road-ID lookups and directed transition keys."""
import torch
from torch import Tensor


def road_ids_to_node_indices(edge_ids: Tensor, graph_edge_ids: Tensor) -> Tensor:
    """Map original road IDs to their zero-based PyG node indices.

    Parameters
    ----------
    edge_ids : Tensor
        Original road IDs to look up. Can have any shape.
    graph_edge_ids : Tensor
        One-dimensional tensor containing original road IDs in PyG node
        order. Road IDs must be unique but do not need to be sorted.

    Returns
    -------
    Tensor
        PyG node indices with the same shape as edge_ids.

    Raises
    ------
    ValueError
        If graph_edge_ids is empty, is not one-dimensional, contains
        duplicate IDs, or does not contain all requested road IDs.

    Notes
    -----
    An original edge_id of 0 is a valid road ID and is not treated
    as padding.
    """
    if graph_edge_ids.ndim != 1 or graph_edge_ids.numel() == 0:
        raise ValueError("graph_edge_ids must be a nonempty 1D tensor.")

    sorted_ids, node_indices = graph_edge_ids.to(edge_ids.device).long().sort()

    if torch.unique_consecutive(sorted_ids).numel() != sorted_ids.numel():
        raise ValueError("graph_edge_ids contains duplicates.")

    requested = edge_ids.long().reshape(-1)
    positions = torch.searchsorted(sorted_ids, requested)
    safe_positions = positions.clamp(max=sorted_ids.numel() - 1)

    matched = (positions < sorted_ids.numel()) & (
        sorted_ids[safe_positions] == requested
    )

    if not matched.all():
        raise ValueError("Some road IDs are missing from the PyG graph.")

    return node_indices[safe_positions].reshape(edge_ids.shape)


def encode_transition_keys(
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
    road_id_base: int,
) -> torch.Tensor:
    """Encode directed road transitions as integer keys.

    Each transition is encoded as source_id * road_id_base + target_id,
    allowing efficient comparison, counting, and identification of
    unique directed edges without constructing a dense adjacency matrix.

    Parameters
    ----------
    source_ids : Tensor
        Source road or node IDs.
    target_ids : Tensor
        Destination road or node IDs with the same shape as source_ids.
    road_id_base : int
        A positive integer greater than every source and destination ID.
        Typically the number of nodes when using zero-based node indices.

    Returns
    -------
    Tensor
        Integer transition keys with the same shape as the input tensors.

    Notes
    -----
    IDs must be nonnegative and smaller than road_id_base.
    Transitions from A to B and B to A have different keys when A and
    B are different roads.
    """
    return source_ids.long() * road_id_base + target_ids.long()
