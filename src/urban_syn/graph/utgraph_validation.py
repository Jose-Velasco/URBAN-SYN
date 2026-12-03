"""Validate road sequences passed directly to the UTGraph builder."""
from collections.abc import Sequence

import torch
from torch import Tensor


def validate_road_sequences(sequences: Sequence[Tensor], split: str) -> None:
    """Require nonempty CPU long tensors containing nonnegative original road IDs."""
    if not sequences:
        raise ValueError(f"{split} sequences cannot be empty.")
    for index, sequence in enumerate(sequences):
        if (
            not isinstance(sequence, Tensor)
            or sequence.ndim != 1
            or sequence.numel() == 0
            or sequence.dtype != torch.long
            or sequence.device.type != "cpu"
        ):
            raise ValueError(f"{split} sequence {index} must be a nonempty CPU long tensor.")
        if (sequence < 0).any():
            raise ValueError(f"{split} sequence {index} contains a negative road edge_id.")
