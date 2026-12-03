"""Prepare or locate graph caches shared by joint and GNN pretraining runs."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from urban_syn.graph.cache import (
    GraphCachePaths, graph_cache_paths, graph_type, require_files, resolve_graph_paths, validate_cache_root,
)
from urban_syn.graph.config import load_graph_config

if TYPE_CHECKING:
    from .config import ResolvedExperimentConfig
    from urban_syn.link_pretrain.config import ResolvedLinkPretrainConfig


def resolve_graph_settings(config: ResolvedExperimentConfig | ResolvedLinkPretrainConfig) -> dict:
    """Resolve graph YAML paths identically for preparation and later loads."""
    settings = load_graph_config(config.settings.paths.graph_config)
    resolved = resolve_graph_paths(settings, config.project_root)
    if graph_type(resolved) == "reduced_utgraph":
        # Link pretraining has no trajectory paths in its experiment settings.
        # Joint experiments must use the same road sequences as the graph.
        paths = config.settings.paths
        for name in ("train_sequences", "test_sequences"):
            if hasattr(paths, name):
                value = getattr(paths, name)
                if value is None or Path(value).resolve() != Path(resolved["dataset"][name]):
                    raise ValueError(f"Reduced UTGraph dataset.{name} must match experiment paths.{name}.")
    return resolved


def experiment_graph_paths(config: ResolvedExperimentConfig | ResolvedLinkPretrainConfig) -> GraphCachePaths:
    """Return source and processed paths for the configured graph type."""
    return graph_cache_paths(resolve_graph_settings(config))


def graph_paths(config: ResolvedExperimentConfig) -> tuple[Path, Path, tuple[Path, ...]]:
    """Return root, primary graph source and processed paths (legacy interface)."""
    paths = experiment_graph_paths(config)
    return paths.root, paths.sources[0], paths.processed


def graph_rebuild_sources(config: ResolvedExperimentConfig) -> tuple[Path, ...]:
    """Return additional graph inputs required by the selected cache policy."""
    return experiment_graph_paths(config).required_sources[1:]


def prepare_experiment_graph(
    config: ResolvedExperimentConfig | ResolvedLinkPretrainConfig,
    allow_node2vec_training: bool = True,
) -> None:
    """Prepare shared graph artifacts only when needed.

    Physical graphs retain the existing cache policy. Reduced graphs verify
    source contents, topology and Node2Vec compatibility, then load or train
    the shared features. Standalone generation can request load-only behavior.
    """
    from urban_syn.graph.config import build_dataset_from_config

    settings = resolve_graph_settings(config)
    validate_cache_root(settings)
    paths = graph_cache_paths(settings)
    reduced = graph_type(settings) == "reduced_utgraph"
    if not reduced and all(path.is_file() for path in paths.processed):
        print(f"  Road graph cache already exists: {paths.root / 'processed'}", flush=True)
        return

    require_files(paths.required_sources, "Graph preparation requires")
    if reduced:
        from urban_syn.pipeline.log_utils import run_logging

        with run_logging(logger_name="urban_syn"):
            build_dataset_from_config(settings, runtime=config.settings.runtime,
                                      prepare=allow_node2vec_training)
    else:
        build_dataset_from_config(settings)
    require_files(paths.processed, "Graph builder did not produce")
    print(f"  Road graph cache ready: {paths.root / 'processed'}", flush=True)
