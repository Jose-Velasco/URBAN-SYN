"""Prepare or load the reduced graph and its independent frozen features."""
from collections.abc import Mapping
from contextlib import nullcontext
from functools import partial
import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from urban_syn.graph.cache import graph_cache_paths, read_node2vec_config, require_files, validate_cache_root
from urban_syn.graph.utgraph_builder import UTGraphBuilder
from urban_syn.graph.utgraph_cache import node2vec_cache_path, preparation_lock
from urban_syn.graph.utgraph_dataset import ReducedUTGraphDataset
from urban_syn.node2vec.artifacts import load_node2vec_embeddings
from urban_syn.node2vec.training import prepare_node2vec_embeddings
from urban_syn.runtime import RuntimeSettings, resolve_device

logger = logging.getLogger(__name__)


def _attach_embeddings(graph: Data, embeddings: Tensor, graph_id: str, embedding_id: str) -> Data:
    """Attach frozen features on access without writing them into the graph cache."""
    graph.x = embeddings
    graph.graph_fingerprint = graph_id
    graph.node2vec_fingerprint = embedding_id
    return graph


def build_reduced_dataset(
    config: Mapping[str, Any], force_reload: bool, runtime: RuntimeSettings | None,
    device: torch.device | str | None, prepare: bool,
) -> ReducedUTGraphDataset:
    """Return a reduced dataset with compatible frozen Node2Vec features.

    Preparation serializes writers sharing the same root. Loading only does
    not train or overwrite anything. An explicit saved embedding path is
    always load-only, even during preparation. The topology file never
    contains embeddings; PyG applies the feature attachment on access.
    """
    paths = graph_cache_paths(config)
    require_files(paths.sources, "Missing Reduced UTGraph inputs")
    dataset_config = config["dataset"]
    settings, explicit_path = read_node2vec_config(config)
    with preparation_lock(paths.root) if prepare else nullcontext():
        validate_cache_root(config)
        dataset = ReducedUTGraphDataset(
            paths.root, dataset_config["train_sequences"], dataset_config["test_sequences"],
            UTGraphBuilder(), force_reload=force_reload, prepare=prepare,
        )
        graph = dataset[0]
        embedding_path = explicit_path or node2vec_cache_path(paths.root, dataset.graph_id, settings)
        if explicit_path is not None or not prepare or embedding_path.is_file():
            require_files((embedding_path,), "Saved Node2Vec embeddings missing; run prepare-graph")
            embeddings = load_node2vec_embeddings(embedding_path, graph, settings)
        else:
            if runtime is None:
                raise ValueError("New Node2Vec embeddings require experiment runtime settings.")
            training_device = resolve_device(runtime.device) if device is None else device
            embeddings = prepare_node2vec_embeddings(graph, settings, embedding_path, runtime, training_device)
        embedding_id = hashlib.sha256(embeddings.contiguous().numpy().tobytes()).hexdigest()
        dataset.transform = partial(_attach_embeddings, embeddings=embeddings,
                                    graph_id=dataset.graph_id, embedding_id=embedding_id)
        logger.info("Frozen Node2Vec features: %s (%s)", embedding_path, embedding_id[:12])
    return dataset
