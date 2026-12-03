"""Shared graph configuration paths and cache requirements, without importing PyG."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from urban_syn.node2vec.config import Node2VecSettings


def graph_type(config: Mapping[str, Any]) -> str:
    """Select the graph type; existing YAML files default to the physical graph."""
    dataset = config.get("dataset")
    if not isinstance(dataset, Mapping):
        raise ValueError("Graph configuration requires a dataset mapping.")
    kind = dataset.get("type", "physical")
    if kind not in ("physical", "reduced_utgraph"):
        raise ValueError(f"Unsupported dataset.type: {kind!r}")
    return kind


def validate_graph_config(config: Mapping[str, Any]) -> None:
    """Validate graph-specific configuration without reading source data."""
    kind = graph_type(config)
    dataset = config["dataset"]
    names = ("root", "network_path") if kind == "physical" else (
        "root", "train_sequences", "test_sequences"
    )
    for name in names:
        if not isinstance(dataset.get(name), (str, Path)) or not str(dataset[name]).strip():
            raise ValueError(f"Graph configuration requires dataset.{name}.")
    if kind == "physical":
        if not isinstance(config.get("features"), Mapping):
            raise ValueError("Physical graph configuration requires a features mapping.")
        return

    unknown = set(dataset) - {"type", "root", "train_sequences", "test_sequences", "network_path", "layer"}
    if unknown:
        raise ValueError(f"Unsupported Reduced UTGraph dataset settings: {sorted(unknown)}")
    if Path(dataset["train_sequences"]) == Path(dataset["test_sequences"]):
        raise ValueError("Reduced UTGraph requires separate train and test sequence files.")
    if config.get("features"):
        raise ValueError("Reduced UTGraph uses Node2Vec rather than physical road features.")
    graph = config.get("graph", {})
    if not isinstance(graph, Mapping) or set(graph) - {"allow_self_loops"}:
        raise ValueError("Reduced UTGraph does not support physical graph transforms.")
    if graph.get("allow_self_loops", True) is not True:
        raise ValueError("Reduced UTGraph retains observed same-road transitions.")
    model = config.get("model", {})
    if not isinstance(model, Mapping) or model.get("node_features", ["x"]) != ["x"]:
        raise ValueError("Reduced UTGraph requires model.node_features: [x].")
    read_node2vec_config(config)


def read_node2vec_config(config: Mapping[str, Any]) -> tuple[Node2VecSettings, Path | None]:
    """Separate Node2Vec learning settings from the optional saved file path."""
    from urban_syn.node2vec.config import Node2VecSettings

    raw = config.get("node2vec", {})
    if not isinstance(raw, Mapping):
        raise ValueError("node2vec must be a mapping.")
    options = dict(raw)
    path = options.pop("pretrained_embeddings", None)
    if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
        raise ValueError("node2vec.pretrained_embeddings must be a path or null.")
    return Node2VecSettings.model_validate(options), Path(path) if path is not None else None


def project_path(value: str | Path, project_root: Path) -> Path:
    """Resolve graph inputs and outputs relative to the repository root."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()


def resolve_graph_paths(config: Mapping[str, Any], project_root: Path) -> dict[str, Any]:
    """Normalize all graph paths while leaving the original settings unchanged."""
    validate_graph_config(config)
    result = dict(config)
    dataset = dict(config["dataset"])
    for name in ("root", "network_path", "train_sequences", "test_sequences"):
        if dataset.get(name) is not None:
            dataset[name] = str(project_path(dataset[name], project_root))
    result["dataset"] = dataset
    if graph_type(config) == "reduced_utgraph":
        node2vec = dict(config.get("node2vec", {}))
        if node2vec.get("pretrained_embeddings") is not None:
            node2vec["pretrained_embeddings"] = str(project_path(node2vec["pretrained_embeddings"], project_root))
        result["node2vec"] = node2vec
    else:
        graph = config.get("graph") or {}
        transforms = graph.get("transforms") or {}
        transition = transforms.get("edge_transition_count") or {}
        if transition.get("enabled", False):
            match_csv = transition.get("match_csv")
            if not isinstance(match_csv, str) or not match_csv.strip():
                raise ValueError("graph.transforms.edge_transition_count.match_csv is required.")
            result["graph"] = {**graph, "transforms": {**transforms, "edge_transition_count": {
                **transition, "match_csv": str(project_path(match_csv, project_root))
            }}}
    return result


def graph_cache_filenames(kind: str) -> tuple[str, str]:
    """Return the two required processed files for the selected graph type."""
    if kind == "physical":
        return "road_graph.pt", "preprocessor.joblib"
    if kind == "reduced_utgraph":
        return "road_graph.pt", "graph_metadata.json"
    raise ValueError(f"Unsupported graph type: {kind!r}")


@dataclass(frozen=True)
class GraphCachePaths:
    """Input paths and graph files required by the selected dataset type."""

    root: Path
    sources: tuple[Path, ...]
    processed: tuple[Path, ...]
    rebuild_sources: tuple[Path, ...] = ()

    @property
    def required_sources(self) -> tuple[Path, ...]:
        """Return input files needed for preparation or existing-cache validation."""
        extra = () if all(path.is_file() for path in self.processed) else self.rebuild_sources
        return (*self.sources, *extra)


def graph_cache_paths(config: Mapping[str, Any]) -> GraphCachePaths:
    """Describe graph cache paths using already resolved configuration values.

    Reduced graphs always require the two source Parquets to verify cache
    identity. Explicit saved embeddings are also required if configured.
    Physical graphs keep their existing GeoPackage and optional CSV policy.
    """
    dataset = config["dataset"]
    root = Path(dataset["root"])
    processed = root / "processed"
    kind = graph_type(config)
    files = tuple(processed / name for name in graph_cache_filenames(kind))
    if kind == "reduced_utgraph":
        sources = (Path(dataset["train_sequences"]), Path(dataset["test_sequences"]))
        _, embeddings = read_node2vec_config(config)
        if embeddings is not None:
            sources = (*sources, embeddings)
        return GraphCachePaths(root, sources, files)
    transforms = (config.get("graph") or {}).get("transforms") or {}
    transition = transforms.get("edge_transition_count") or {}
    extra = (Path(transition["match_csv"]),) if transition.get("enabled", False) else ()
    return GraphCachePaths(root, (Path(dataset["network_path"]),),
                           files, extra)


def require_files(paths: tuple[Path, ...], description: str) -> None:
    """Fail with all missing paths instead of rebuilding during a read-only load."""
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{description}: {', '.join(missing)}")


def validate_cache_root(config: Mapping[str, Any]) -> None:
    """Prevent one graph type from overwriting the other type's processed graph."""
    kind = graph_type(config)
    other_kind = "physical" if kind == "reduced_utgraph" else "reduced_utgraph"
    root = Path(config["dataset"]["root"])
    other_metadata = root / "processed" / graph_cache_filenames(other_kind)[1]
    if other_metadata.exists():
        raise ValueError(f"Cache root belongs to {other_kind}: {root}. Choose a separate dataset.root.")
