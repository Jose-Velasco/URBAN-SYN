"""Save and load frozen road embeddings with graph compatibility checks."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from urban_syn.torch_io import write_torch_file

from .config import Node2VecSettings
from .validation import validate_embeddings, validate_road_graph

if TYPE_CHECKING:
    from torch_geometric.data import Data


def graph_fingerprint(graph: Data) -> str:
    """Identify the exact road ordering, weighted edges and isolation mask.

    Graph inputs are hashed on CPU, including shape and dtype. Different
    graph orderings are deliberately considered incompatible. Source file
    tracking and cache directory selection are handled by graph preparation.
    """
    digest = hashlib.sha256()
    for name in ("edge_id", "edge_index", "edge_transition_count", "isolated_node_mask"):
        tensor = getattr(graph, name).detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def save_node2vec_embeddings(path: str | Path, graph: Data, embeddings: Tensor,
                             settings: Node2VecSettings) -> None:
    """Atomically save final embeddings and the information needed to reuse them.

    Parameters
    ----------
    path : str or Path
        Destination .pt file.
    graph : Data
        Original Reduced UTGraph, before any link-prediction edge splitting.
    embeddings : Tensor
        Frozen [N, embedding_dim] road vectors in graph.edge_id order.
    settings : Node2VecSettings
        Exact settings used for pretraining.
    """
    validate_road_graph(graph)
    validate_embeddings(embeddings, graph, settings.embedding_dim)
    write_torch_file(Path(path), {
        "format_version": 2,
        "graph_fingerprint": graph_fingerprint(graph),
        "edge_id": graph.edge_id.detach().cpu().clone(),
        "settings": settings.embedding_settings(),
        "embeddings": embeddings.detach().cpu().clone(),
    })


def load_node2vec_embeddings(path: str | Path, graph: Data,
                             settings: Node2VecSettings | None = None) -> Tensor:
    """Load frozen CPU embeddings after checking their graph and saved settings.

    Parameters
    ----------
    path : str or Path
        Previously saved embedding file from a trusted project run.
    graph : Data
        Graph whose node order, edges, weights and isolation mask must match.
    settings : Node2VecSettings or None
        If supplied, require the same embedding settings. Worker count and
        prefetch depth may differ. Otherwise use the saved settings.

    Returns
    -------
    Tensor
        Detached float32 embeddings of shape [N, embedding_dim].

    Raises
    ------
    ValueError
        If the file format, graph, road ordering, settings or embeddings differ
        from what is expected.
    """
    validate_road_graph(graph)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 2:
        raise ValueError("Unsupported Node2Vec embedding file format.")
    if payload.get("graph_fingerprint") != graph_fingerprint(graph):
        raise ValueError("Saved Node2Vec embeddings do not match the weighted road graph.")
    saved_ids = payload.get("edge_id")
    if not isinstance(saved_ids, Tensor) or not torch.equal(saved_ids, graph.edge_id.cpu()):
        raise ValueError("Saved Node2Vec road IDs do not match graph node order.")
    saved_settings = _read_saved_settings(payload.get("settings"))
    if settings is not None and settings.embedding_settings() != saved_settings.embedding_settings():
        raise ValueError("Saved Node2Vec training settings do not match the requested settings.")
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, Tensor):
        raise ValueError("Node2Vec embedding file is missing its embedding tensor.")
    validate_embeddings(embeddings, graph, saved_settings.embedding_dim)
    return embeddings.detach().float()


def _read_saved_settings(settings: object) -> Node2VecSettings:
    """Read version-2 learning settings, ignoring former loader fields.

    Earlier version-2 files stored worker count and prefetch depth with
    the learning parameters. Neither affects embedding compatibility.
    Unknown learning fields are still rejected by Node2VecSettings.
    """
    if isinstance(settings, dict):
        settings = {
            name: value for name, value in settings.items()
            if name not in {"num_workers", "prefetch_factor"}
        }
    return Node2VecSettings.model_validate(settings)
