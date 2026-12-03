"""Link prediction with the existing road-GNN encoder and configured scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch import Tensor, nn

from .config import ResolvedLinkPretrainConfig
from .data import LinkBatch
from .scorers import LinkScorer, build_link_scorer
from .validation import validate_link_logits

if TYPE_CHECKING:
    from torch_geometric.data import Data


@dataclass(frozen=True)
class LinkScores:
    """Raw link logits with positive-to-negative row alignment.

    Attributes:
        positive: One logit per observed directed link, shape ``[P]``.
        negative: One row of negative-link logits per positive, shape
            ``[P, amount]``. These scores are not probabilities.
    """

    positive: Tensor
    negative: Tensor

    def __post_init__(self) -> None:
        """Require nonempty, source-aligned logits with matching dtype and device."""
        validate_link_logits(self.positive, self.negative)


class RoadLinkPredictionModel(nn.Module):
    """Combine the road encoder and a configurable link scorer."""

    def __init__(self, encoder: nn.Module, decoder: LinkScorer) -> None:
        """Keep the encoder and decoder together for optimization/checkpointing.

        Args:
            encoder: Road encoder that maps node/edge features to ``[N, D]``.
            decoder: Road-pair scorer that accepts embeddings of width ``D``.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, train_graph: Data) -> Tensor:
        """Embed roads using only the training message-passing graph.

        Args:
            train_graph: Device-ready PyG training split with node features
                ``x``, training ``edge_index``, and optional aligned
                ``edge_attr``. Held-out edges must not be included.

        Returns:
            Embeddings for all roads, shape ``[N, embedding_dim]``.
        """
        from urban_syn.gnn.encoding import encode_road_graph

        return encode_road_graph(self.encoder, train_graph)

    def score_batch(
        self,
        embeddings: Tensor,
        batch: LinkBatch,
        non_blocking: bool = True
    ) -> LinkScores:
        """Score sampled links using embeddings computed once for the graph.

        Args:
            embeddings: Road embeddings, shape ``[N, embedding_dim]``.
            batch: CPU sampling output with sources and positives ``[P]``
                and source-aligned negative destinations ``[P, amount]``.
            non_blocking: Permit asynchronous index transfers when CPU
                batches are pinned and embeddings are on CUDA.

        Returns:
            Positive and negative logits on the embeddings' device.

        Raises:
            ValueError: If the sampled batch has no positive links.
        """
        if batch.positive_src.numel() == 0:
            raise ValueError("Cannot score an empty link batch; skip this training step.")

        # Sampling stays on the CPU. Only the selected road IDs are moved
        # to the GPU; the graph and its embeddings already reside there.
        sources = batch.positive_src.to(embeddings.device, non_blocking=non_blocking)
        destinations = batch.positive_dst.to(embeddings.device, non_blocking=non_blocking)
        negatives = batch.negative_dst.to(embeddings.device, non_blocking=non_blocking)

        # Each positive source must be paired with every negative in its row.
        negative_sources = sources.unsqueeze(1).expand_as(negatives)
        positive_logits = self.decoder(embeddings, sources, destinations)
        negative_logits = self.decoder(embeddings, negative_sources, negatives)

        return LinkScores(positive=positive_logits, negative=negative_logits)

    def forward(
        self,
        train_graph: Data,
        batch: LinkBatch,
        non_blocking: bool = True
    ) -> LinkScores:
        """Encode the training graph and score one sampled link batch.

        Args:
            train_graph: Device-ready training-only message graph.
            batch: CPU ``LinkBatch`` returned by the sampling DataLoader.
            non_blocking: Allow asynchronous index transfers if pinned.

        Returns:
            ``LinkScores`` with ``[P]`` positives and ``[P, amount]`` negatives.
        """
        embeddings = self.encode(train_graph)
        return self.score_batch(embeddings, batch, non_blocking=non_blocking)


def build_link_prediction_model(
    train_graph: Data,
    config: ResolvedLinkPretrainConfig
) -> RoadLinkPredictionModel:
    """Construct the existing road encoder and configured link scorer.

    Args:
        train_graph: PyG training message graph with selected node and edge
            features. No validation or test links may be used for messages.
        config: Validated experiment settings and the graph's GNN settings.

    Returns:
        New model containing a ``RoadGNNEncoder`` and the configured scorer.
        The caller is responsible for moving it to the selected device.

    Raises:
        ValueError: If the graph features or GNN settings are invalid.
    """
    from urban_syn.gnn.config import parse_gnn_config
    from urban_syn.gnn.encoder import RoadGNNEncoder
    from urban_syn.gnn.factory import make_conv_factory

    gnn_settings = parse_gnn_config(config.graph_settings["model"]["gnn"])
    encoder = RoadGNNEncoder.from_graph(
        train_graph,
        gnn_settings,
        make_conv_factory(gnn_settings)
    )
    decoder = build_link_scorer(
        embedding_dim=gnn_settings.output_dim,
        settings=config.settings.pretraining.decoder
    )
    return RoadLinkPredictionModel(encoder, decoder)
