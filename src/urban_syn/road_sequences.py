"""Read and validate prepared FMM sequences for graph and diffusion datasets."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor


def read_prepared_sequences(
    path: Path,
    min_points: int,
) -> tuple[list[int], list[Tensor], list[Tensor], int]:
    """Load prepared map-matched road sequences from a Parquet file.

    Trajectories shorter than min_points are excluded. Each remaining
    trajectory is validated before being returned.

    Parameters
    ----------
    path : Path
        Path to the prepared Parquet file containing fmm_id, edge_ids,
        rates, and num_points columns.
    min_points : int
        Minimum number of observations required to retain a trajectory.

    Returns
    -------
    fmm_ids : list[int]
        FMM trajectory IDs for the retained trajectories.
    edge_sequences : list[Tensor]
        Ordered original road IDs for each trajectory, stored as int64
        tensors.
    rate_sequences : list[Tensor]
        Corresponding positions along each road, stored as float32
        tensors.
    filtered_count : int
        Number of trajectories excluded for having fewer than min_points
        observations.

    Raises
    ------
    ValueError
        If min_points is less than 1 or a retained trajectory contains
        invalid sequence data.
    """
    if min_points < 1:
        raise ValueError("min_points must be at least 1.")

    frame = pd.read_parquet(
        path,
        columns=["fmm_id", "edge_ids", "rates", "num_points"],
    )
    fmm_ids: list[int] = []
    edge_sequences: list[Tensor] = []
    rate_sequences: list[Tensor] = []
    filtered_count = 0

    for fmm_id, edge_ids, rates, num_points in frame.itertuples(index=False, name=None):
        length = int(num_points)
        if length < min_points:
            filtered_count += 1
            continue

        # Parquet may return read-only NumPy arrays. Create writable copies before
        # converting to tensors to avoid sharing potentially immutable memory.
        edges = torch.from_numpy(np.array(edge_ids, dtype=np.int64, copy=True))
        positions = torch.from_numpy(np.array(rates, dtype=np.float32, copy=True))

        validate_prepared_sequence(fmm_id, edges, positions, length)

        fmm_ids.append(int(fmm_id))
        edge_sequences.append(edges)
        rate_sequences.append(positions)

    return fmm_ids, edge_sequences, rate_sequences, filtered_count


def validate_prepared_sequence(
    fmm_id: int,
    edge_ids: Tensor,
    rates: Tensor,
    expected_length: int,
) -> None:
    """Validate the structure and values of a prepared road sequence.

    Parameters
    ----------
    fmm_id : int
        FMM trajectory ID used to identify the trajectory in error messages.
    edge_ids : Tensor
        One-dimensional tensor containing original road IDs.
    rates : Tensor
        One-dimensional tensor containing corresponding positions along
        each road.
    expected_length : int
        Expected number of observations in the trajectory.

    Raises
    ------
    ValueError
        If either tensor is not one-dimensional, sequence lengths do not
        match expected_length, expected_length is less than 1, road IDs
        are negative, or rates are non-finite or outside [0, 1].
    """
    if (
        edge_ids.ndim != 1
        or rates.ndim != 1
        or len(edge_ids) != expected_length
        or len(rates) != expected_length
        or expected_length < 1
    ):
        raise ValueError(f"FMM trajectory {fmm_id} has inconsistent sequence lengths.")
    if (edge_ids < 0).any():
        raise ValueError(f"FMM trajectory {fmm_id} has a negative road edge_id.")
    if not torch.isfinite(rates).all() or ((rates < 0) | (rates > 1)).any():
        raise ValueError(f"FMM trajectory {fmm_id} has rates outside [0, 1].")
