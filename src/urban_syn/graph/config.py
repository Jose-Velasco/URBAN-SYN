"""Thin YAML adapter for road-graph preparation; core APIs stay YAML-free."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

import yaml

from urban_syn.graph.cache import (
    graph_cache_paths, graph_type, require_files, validate_cache_root, validate_graph_config,
)

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import InMemoryDataset
    from urban_syn.runtime import RuntimeSettings


def load_graph_config(path: str | Path) -> dict[str, Any]:
    """Read graph YAML and check the selected dataset's required settings."""
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Graph YAML must contain a mapping at its root.")
    validate_graph_config(config)
    return config


def _validate_build_dataset_from_config(dataset, features, graph) -> None:
    if not isinstance(dataset, Mapping) or not isinstance(features, Mapping) or not isinstance(graph, Mapping):
        raise ValueError("dataset, features, and graph must be mappings.")
    if any(key not in dataset for key in ("root", "network_path")):
        raise ValueError("dataset.root and dataset.network_path are required.")
    if unknown := set(features) - {"numeric", "categorical", "boolean", "geometry"}:
        raise ValueError(f"Unsupported feature groups: {sorted(unknown)}")
    if unknown := set(graph) - {"allow_self_loops", "transforms"}:
        raise ValueError(f"Unsupported graph settings: {sorted(unknown)}")


def _build_physical_dataset(config: Mapping[str, Any], force_reload: bool, prepare: bool) -> InMemoryDataset:
    """Keep the existing physical road builder and fitted preprocessor path."""
    from .builder import RoadGraphBuilder
    from .dataset import RoadGraphDataset
    from .features import SklearnRoadFeatureEncoder, make_road_preprocessor
    from .transforms import make_graph_pre_transform

    dataset = config["dataset"]
    features = config["features"]
    graph = config.get("graph", {})
    _validate_build_dataset_from_config(dataset, features, graph)
    if not prepare:
        require_files(graph_cache_paths(config).processed, "Processed graph artifact missing; run prepare-graph")

    preprocessor = make_road_preprocessor(
        numeric_columns=features.get("numeric", ()),
        categorical_columns=features.get("categorical", ()),
        boolean_columns=features.get("boolean", ()),
        geometry_columns=features.get("geometry", ()),
    )
    builder = RoadGraphBuilder(
        feature_encoder=SklearnRoadFeatureEncoder(preprocessor),
        allow_self_loops=graph.get("allow_self_loops", False),
    )
    return RoadGraphDataset(
        root=dataset["root"],
        network_path=dataset["network_path"],
        builder=builder,
        layer=dataset.get("layer", "roads"),
        pre_transform=make_graph_pre_transform(graph.get("transforms")),
        force_reload=force_reload,
    )


def build_dataset_from_config(
    config: Mapping[str, Any], force_reload: bool = False,
    runtime: RuntimeSettings | None = None, device: torch.device | str | None = None,
    prepare: bool = True,
) -> InMemoryDataset:
    """Construct or load the selected PyG graph dataset.

    Parameters
    ----------
    config : Mapping[str, Any]
        Graph configuration with paths resolved relative to the project root.
        Existing configurations without dataset.type select the physical graph.
    force_reload : bool
        Rebuild graph topology. Matching Node2Vec embeddings can still be reused.
    runtime : RuntimeSettings or None
        Experiment runtime settings, required only when training Node2Vec.
    device : torch.device or str or None
        Optional resolved training device. Otherwise use runtime.device,
        only when training new Node2Vec embeddings.
    prepare : bool
        Allow preparation. False requires a complete compatible cache and
        never builds a graph or trains Node2Vec.

    Returns
    -------
    InMemoryDataset
        Single PyG graph with the configured base features available on access.
    """
    validate_graph_config(config)
    validate_cache_root(config)
    if force_reload and not prepare:
        raise ValueError("force_reload requires graph preparation.")
    if graph_type(config) == "physical":
        return _build_physical_dataset(config, force_reload, prepare)
    from .utgraph_preparation import build_reduced_dataset
    return build_reduced_dataset(config, force_reload, runtime, device, prepare)
