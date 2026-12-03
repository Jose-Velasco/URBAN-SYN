"""Shared metadata for Reduced UTGraph inputs and checkpoints."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch_geometric.data import Data


def copy_reduced_graph_metadata(source: Data, target: Data) -> None:
    """Preserve full-graph identities and the original road isolation mask.

    These attributes describe the graph before any link-prediction split.
    They must not be recalculated from the split's message-passing edges.
    Tensor attributes remain on the source device until the caller moves
    the target graph with Data.to().
    """
    for name in ("isolated_node_mask", "graph_fingerprint", "node2vec_fingerprint"):
        value = getattr(source, name, None)
        if value is not None:
            setattr(target, name, value)


def reduced_graph_identity(graph: Data) -> dict[str, str] | None:
    """Return the exact weighted graph and frozen embedding identities.

    A physical graph has no reduced-graph metadata and returns None.
    Reduced graphs must provide both fingerprints and their isolation mask.
    The fingerprints are calculated once during graph preparation, before
    any link-prediction edge splitting. They identify the shared inputs,
    not the subset of edges used for message passing.
    """
    graph_id = getattr(graph, "graph_fingerprint", None)
    embedding_id = getattr(graph, "node2vec_fingerprint", None)
    mask = getattr(graph, "isolated_node_mask", None)
    if graph_id is None and embedding_id is None and mask is None:
        return None
    if not all(isinstance(value, str) and value for value in (graph_id, embedding_id)):
        raise ValueError("Reduced UTGraph requires both graph and Node2Vec fingerprints.")
    if mask is None:
        raise ValueError("Reduced UTGraph requires its original isolated_node_mask.")
    return {"graph_fingerprint": graph_id, "node2vec_fingerprint": embedding_id}


def reduced_graph_mismatches(saved: object, graph: Data) -> list[str]:
    """Explain incompatible reduced-graph inputs without restricting physical graphs.

    Legacy physical-network checkpoints have no reduced_graph_identity and
    remain compatible with other physical graphs. Reduced graphs require
    exact matches for both the weighted topology and the frozen Node2Vec
    embeddings, in either direction of checkpoint transfer.
    """
    current = reduced_graph_identity(graph)
    if saved is None and current is None:
        return []
    if current is None:
        return ["Reduced UTGraph checkpoint cannot be loaded into a physical road graph."]
    if not isinstance(saved, Mapping):
        return ["Checkpoint lacks Reduced UTGraph identity; use a checkpoint trained with the same frozen Node2Vec features."]
    return [
        f"{name} differs: checkpoint={saved.get(name)}, graph={value}"
        for name, value in current.items() if saved.get(name) != value
    ]
