"""Cache identity and preparation locks for Reduced UTGraph."""
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from urban_syn.node2vec.config import Node2VecSettings


def source_identity(train_path: Path, test_path: Path, min_points: int) -> dict:
    """Identify source content and the sequence filter without loading Parquets.

    Hashing file bytes detects changed input even when filenames and sizes
    are unchanged. Runtime and GNN settings do not affect graph identity.
    """
    def file_hash(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return {"format_version": 1, "min_points": min_points,
            "train_sha256": file_hash(train_path), "test_sha256": file_hash(test_path)}


def read_graph_metadata(path: Path) -> dict:
    """Read the metadata written after a successful graph cache save."""
    with path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid Reduced UTGraph metadata: {path}")
    return metadata


def graph_cache_matches(graph_path: Path, metadata_path: Path, identity: Mapping) -> bool:
    """Check whether both graph cache files belong to the current inputs."""
    if not graph_path.is_file() or not metadata_path.is_file():
        return False
    return read_graph_metadata(metadata_path).get("source_identity") == identity


def node2vec_cache_path(root: Path, graph_id: str, settings: Node2VecSettings) -> Path:
    """Select an embedding file by graph and learning settings, not runtime."""
    content = json.dumps(settings.embedding_settings(), sort_keys=True, separators=(",", ":"))
    settings_id = hashlib.sha256(content.encode()).hexdigest()
    return root / "node2vec" / "v2" / graph_id / settings_id / "embeddings.pt"


@contextmanager
def preparation_lock(root: Path) -> Iterator[None]:
    """Serialize preparation jobs sharing a cache root on Linux/SLURM.

    A persistent lock file is intentional. The OS releases the advisory lock
    when the process exits, including failed or cancelled jobs. Do not delete
    the lock file while jobs can be waiting on it.
    """
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
