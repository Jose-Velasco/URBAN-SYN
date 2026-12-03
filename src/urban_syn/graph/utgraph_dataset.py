"""PyG dataset for a single Reduced UTGraph and separately saved Node2Vec features."""
import json
import logging
from pathlib import Path

from torch_geometric.data import InMemoryDataset

from urban_syn.graph.utgraph_builder import UTGraphBuilder
from urban_syn.graph.cache import graph_cache_filenames, require_files
from urban_syn.graph.utgraph_cache import graph_cache_matches, read_graph_metadata, source_identity
from urban_syn.node2vec.artifacts import graph_fingerprint
from urban_syn.node2vec.validation import validate_road_graph
from urban_syn.torch_io import atomic_output_path

logger = logging.getLogger(__name__)


class ReducedUTGraphDataset(InMemoryDataset):
    """Cache graph topology separately from learned Node2Vec features.

    Parameters
    ----------
    root : str or Path
        Dedicated reduced graph cache directory.
    train_path, test_path : str or Path
        Prepared road sequences. Test roads enter only the vocabulary.
    builder : UTGraphBuilder
        Injected graph builder, shared with Phase 1.
    min_points : int
        Minimum sequence length accepted by the prepared sequence reader.
    force_reload : bool
        Rebuild the topology even if it matches the input files.
    prepare : bool
        Allow graph construction. False is read-only and rejects stale or
        missing caches before PyG can invoke process().

    Notes
    -----
    Callers preparing a shared cache should hold the preparation lock.
    This class never trains Node2Vec or writes a sklearn preprocessor.
    """

    def __init__(self, root: str | Path, train_path: str | Path, test_path: str | Path,
                 builder: UTGraphBuilder, min_points: int = 1,
                 force_reload: bool = False, prepare: bool = True) -> None:
        self.train_path = Path(train_path).expanduser().resolve()
        self.test_path = Path(test_path).expanduser().resolve()
        if self.train_path == self.test_path:
            raise ValueError("Reduced UTGraph requires separate train and test sequence files.")
        self.builder = builder
        self.min_points = min_points
        self.prepare = prepare
        self.source_identity = source_identity(self.train_path, self.test_path, min_points)
        processed = Path(root) / "processed"
        graph_path, metadata_path = (processed / name for name in self.processed_file_names)
        if not prepare:
            require_files((graph_path, metadata_path), "Reduced UTGraph cache missing; run prepare-graph")
        matches = graph_cache_matches(graph_path, metadata_path, self.source_identity)
        if not prepare and (force_reload or not matches):
            raise ValueError(f"Reduced UTGraph cache is missing or stale: {processed}. Run prepare-graph.")
        super().__init__(root=str(root), force_reload=force_reload or not matches, log=False)
        self.load(self.processed_paths[0])
        self.graph_id = self._validate_cached_graph()
        logger.info("Loaded Reduced UTGraph: %s (%s)", self.processed_paths[0], self.graph_id[:12])

    @property
    def raw_file_names(self) -> list[str]:
        """Refer to original Parquets without copying them into the cache."""
        return [str(self.train_path), str(self.test_path)]

    @property
    def processed_file_names(self) -> list[str]:
        """Both topology and source metadata must exist for a complete cache."""
        return list(graph_cache_filenames("reduced_utgraph"))

    def _validate_cached_graph(self) -> str:
        graph = self[0]
        validate_road_graph(graph)
        graph_id = graph_fingerprint(graph)
        metadata = read_graph_metadata(Path(self.processed_paths[1]))
        if metadata.get("source_identity") != self.source_identity or metadata.get("graph_fingerprint") != graph_id:
            raise ValueError("Reduced UTGraph cache metadata does not match its source data or topology. Rebuild it.")
        return graph_id

    def process(self) -> None:
        """Build and atomically save the graph, committing metadata last."""
        if not self.prepare:
            raise RuntimeError("Read-only Reduced UTGraph loading cannot rebuild the graph.")
        graph = self.builder.build_from_files(self.train_path, self.test_path, self.min_points)
        validate_road_graph(graph)
        if source_identity(self.train_path, self.test_path, self.min_points) != self.source_identity:
            raise RuntimeError("Prepared road sequence files changed during graph construction.")
        metadata = {"source_identity": self.source_identity, "graph_fingerprint": graph_fingerprint(graph)}
        with atomic_output_path(Path(self.processed_paths[0])) as temporary:
            self.save([graph], str(temporary))
        with atomic_output_path(Path(self.processed_paths[1])) as temporary:
            temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
