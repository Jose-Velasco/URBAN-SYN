"""Convert between FMM road IDs and Diff-RNTraj model IDs.

Important: Convert valid FMM road IDs first, then pad the resulting model-ID sequences with zeros.
This prevents confusion between the valid FMM edge_id=0 and diffusion padding ID 0.
"""
import torch
from torch import Tensor

from urban_syn.road_ids import encode_transition_keys, road_ids_to_node_indices

def edge_ids_to_model_ids(
    edge_ids: Tensor,
    graph_edge_ids: Tensor,
) -> Tensor:
    """Convert FMM road IDs into one-based diffusion model IDs.

    Parameters
    ----------
    edge_ids : Tensor
        Road IDs from FMM, without padding.
    graph_edge_ids : Tensor
        Road IDs in PyG node order.

    Returns
    -------
    Tensor
        Diffusion model IDs, preserving the input shape. with ids starting at 1 since id 0 is reserved for padding in the diffusion model

    Raises
    ------
    ValueError
        If a road ID is missing or the graph contains duplicate IDs.
    """
    return road_ids_to_node_indices(edge_ids, graph_edge_ids) + 1


def model_ids_to_edge_ids(
    model_ids: Tensor,
    graph_edge_ids: Tensor,
) -> Tensor:
    """Convert diffusion model IDs back to road IDs.

    graph_edge_ids: Tensor holds the original shared edge_id that are used to map back to he road network

    Padding ID zero is returned as -1.
    """
    if graph_edge_ids.ndim != 1:
        raise ValueError("graph_edge_ids must be a 1D tensor.")

    if (model_ids < 0).any() or (model_ids > graph_edge_ids.numel()).any():
        raise ValueError("Diffusion model ID is out of range.")

    # results is the output that will hold the edge_ids without the added 0 padding
    result = torch.full_like(model_ids, -1, dtype=torch.long)
    # excludes the 0 padding index since its id is 0
    valid = model_ids > 0

    # minus 1 since each id in graph_edge_ids was increased by 1 in in edge_ids_to_model_ids
    # this selects the road ids of the ones model_ids (basically model_ids are the ideas we want the original edge_ids)
    # this could be all or a subset of all actual edge_ids if model_ids has all the model_ids
    result[valid] = graph_edge_ids.to(model_ids.device).long()[
        model_ids[valid].long() - 1
    ]

    return result
