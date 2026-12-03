"""Build a reduced trajectory-observed road graph from prepared FMM sequences."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from urban_syn.road_ids import encode_transition_keys, road_ids_to_node_indices
from urban_syn.road_sequences import read_prepared_sequences

from .utgraph_validation import validate_road_sequences

if TYPE_CHECKING:
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)


def build_road_vocabulary(
    train_sequences: Sequence[Tensor], test_sequences: Sequence[Tensor]
) -> Tensor:
    """Collect original road IDs from both splits in deterministic order."""
    return torch.unique(torch.cat([*train_sequences, *test_sequences]), sorted=True)


def build_transition_edges(
    train_sequences: Sequence[Tensor], edge_ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Count consecutive training road pairs without crossing trajectory boundaries.

    Returns a sorted directed edge_index [2, E] and integer counts [E].
    Same-road transitions are preserved.
    """
    sources = torch.cat([sequence[:-1] for sequence in train_sequences])
    targets = torch.cat([sequence[1:] for sequence in train_sequences])
    pairs = road_ids_to_node_indices(torch.stack((sources, targets)), edge_ids)

    # Count integer pair keys rather than allocating a dense adjacency matrix.
    num_nodes = edge_ids.numel()
    keys = encode_transition_keys(pairs[0], pairs[1], num_nodes)
    unique_keys, counts = torch.unique(keys, sorted=True, return_counts=True)
    edge_index = torch.stack((unique_keys // num_nodes, unique_keys % num_nodes))
    return edge_index, counts


def build_transition_probabilities(
    edge_index: Tensor, counts: Tensor, num_nodes: int
) -> Tensor:
    """Normalize counts over each road's observed outgoing transitions."""
    sources = edge_index[0]
    totals = counts.new_zeros(num_nodes)
    totals.index_add_(0, sources, counts)
    return counts.float() / totals[sources].float()


def build_isolation_mask(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Identify roads with no observed training transitions to or from
    any different road.

    Same-road transitions are ignored when determining whether a road
    is isolated.

    Parameters
    ----------
    edge_index : Tensor
        Directed graph edges of shape [2, E], containing zero-based
        PyG node indices.
    num_nodes : int
        Total number of nodes in the reduced road vocabulary, including
        roads without any observed training transitions.

    Returns
    -------
    Tensor
        Boolean mask of shape [num_nodes]. True indicates an isolated
        road, and False indicates a road connected to at least one
        different road.

    Notes
    -----
    The mask includes roads appearing exclusively in test trajectories
    and roads whose only observed training transitions are to themselves.

    This mask is used to preserve zero embeddings for isolated roads
    after Node2Vec pretraining and GNN encoding.
    """
    sources, targets = edge_index
    different_roads = sources != targets
    connected = torch.cat((sources[different_roads], targets[different_roads]))
    return torch.bincount(connected, minlength=num_nodes) == 0


class UTGraphBuilder:
    """Construct UTGraph topology independently of Node2Vec training and caching."""

    def build(
        self, train_sequences: Sequence[Tensor], test_sequences: Sequence[Tensor]
    ) -> Data:
        """Build a reduced directed UTGraph from prepared road sequences.

        The road vocabulary is constructed from both training and test
        trajectories, while graph edges and transition counts are derived
        exclusively from consecutive road IDs in training trajectories.
        Same-road transitions are retained.

        Parameters
        ----------
        train_sequences : Sequence[Tensor]
            Training trajectories containing ordered original road IDs.
            Used to construct both the road vocabulary and graph edges.
        test_sequences : Sequence[Tensor]
            Test trajectories containing ordered original road IDs.
            Used only to construct the road vocabulary.

        Returns
        -------
        Data
            PyG graph containing:

            - edge_id: Original road IDs in sorted PyG node order.
            - edge_index: Unique directed training transitions.
            - edge_transition_count: Number of occurrences of each transition.
            - edge_transition_prob: Normalized outgoing transition probabilities.
            - isolated_node_mask: Boolean mask identifying roads without
            transitions to or from another road.
            - num_nodes: Number of roads in the reduced vocabulary.

        Notes
        -----
        Graph edges represent observed trajectory transitions rather than
        physical road connectivity. Transitions are never created across
        trajectory boundaries.

        Node features are not generated by this method. Pretrained Node2Vec
        embeddings are computed separately and attached when loading the graph.
        """
        from torch_geometric.data import Data

        validate_road_sequences(train_sequences, "Training")
        validate_road_sequences(test_sequences, "Test")
        edge_ids = build_road_vocabulary(train_sequences, test_sequences)
        edge_index, counts = build_transition_edges(train_sequences, edge_ids)
        num_nodes = edge_ids.numel()
        probabilities = build_transition_probabilities(edge_index, counts, num_nodes)
        isolated = build_isolation_mask(edge_index, num_nodes)

        # Match existing float32 edge-feature groups for GNN feature selection.
        graph = Data(
            num_nodes=num_nodes,
            edge_id=edge_ids,
            edge_index=edge_index,
            edge_transition_count=counts.float().unsqueeze(1),
            edge_transition_prob=probabilities.unsqueeze(1),
            isolated_node_mask=isolated,
        )
        logger.info(
            "Reduced UTGraph: %d roads, %d directed edges, %d transitions, "
            "%d same-road edges, %d isolated roads.",
            num_nodes, graph.num_edges, int(counts.sum()),
            int((edge_index[0] == edge_index[1]).sum()), int(isolated.sum()),
        )
        return graph

    def build_from_files(
        self, train_path: str | Path, test_path: str | Path, min_points: int = 1
    ) -> Data:
        """Build a reduced UTGraph directly from prepared trajectory Parquet files.

        Uses the shared prepared sequence reader to load and validate
        trajectories before passing their road sequences to build().

        Parameters
        ----------
        train_path : str or Path
            Path to the prepared training trajectory Parquet file.
        test_path : str or Path
            Path to the prepared test trajectory Parquet file.
        min_points : int, default=1
            Minimum number of observations required to retain a trajectory.
            Applied to both training and test trajectories.

        Returns
        -------
        Data
            Reduced PyG UTGraph constructed from the retained trajectories.

        Notes
        -----
        Both files contribute to the reduced road vocabulary, but only the
        training file contributes to graph edges and transition counts.
        """
        _, train_sequences, _, _ = read_prepared_sequences(Path(train_path), min_points)
        _, test_sequences, _, _ = read_prepared_sequences(Path(test_path), min_points)
        return self.build(train_sequences, test_sequences)
