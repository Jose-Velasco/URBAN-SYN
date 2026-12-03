"""Shared atomic PyTorch artifact writes."""
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any
import os
import uuid

import torch


@contextmanager
def atomic_output_path(path: Path) -> Iterator[Path]:
    """Write to a temporary sibling and replace the final file on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_torch_file(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a checkpoint to avoid leaving a partially written file."""
    with atomic_output_path(path) as temporary:
        torch.save(payload, temporary)
