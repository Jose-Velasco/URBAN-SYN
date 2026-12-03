"""Compose road-pair validation and indexing with interchangeable scoring modules."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import DecoderSettings
from .validation import validate_decoder_inputs, validate_embedding_pairs


class DotProductScorer(nn.Module):
    """Return symmetric raw inner products without trainable parameters."""

    def forward(self, sources: Tensor, destinations: Tensor) -> Tensor:
        return (sources * destinations).sum(dim=-1)


class MLPScorer(nn.Module):
    """Score ordered embedding pairs with an injected MLP."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp

    def forward(self, sources: Tensor, destinations: Tensor) -> Tensor:
        pair_features = torch.cat((sources, destinations), dim=-1)
        logits = self.mlp(pair_features.reshape(-1, pair_features.size(-1)))
        return logits.reshape(sources.shape[:-1])


class LinkScorer(nn.Module):
    """Validate and retrieve road pairs, then delegate raw logit computation.

    The injected module accepts two matching [..., D] embedding tensors and
    returns [...] logits. Registering it as a child module handles parameters,
    device transfers, training mode and checkpoint state through PyTorch.
    """

    def __init__(self, embedding_dim: int, strategy: nn.Module) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("Decoder embedding dimension must be positive.")
        self.embedding_dim = embedding_dim
        self.strategy = strategy

    def forward(self, embeddings: Tensor, sources: Tensor, destinations: Tensor) -> Tensor:
        """Score 1D or 2D index pairs without constructing all road pairs."""
        validate_decoder_inputs(embeddings, sources, destinations, self.embedding_dim)
        return self.score_pairs(embeddings[sources], embeddings[destinations])

    def score_pairs(self, sources: Tensor, destinations: Tensor) -> Tensor:
        """Score matching continuous embedding pairs with differentiable logits."""
        validate_embedding_pairs(sources, destinations, self.embedding_dim)
        return self.strategy(sources, destinations)


def build_link_scorer(embedding_dim: int, settings: DecoderSettings) -> LinkScorer:
    """Construct the configured strategy and inject it into the shared scorer."""
    if embedding_dim < 1:
        raise ValueError("Decoder embedding dimension must be positive.")
    if settings.type == "mlp":
        from torch_geometric.nn import MLP

        mlp = MLP(
            in_channels=2 * embedding_dim,
            hidden_channels=settings.hidden_dim,
            out_channels=1,
            num_layers=settings.num_layers,
            act=settings.activation,
            norm=settings.normalization,
            dropout=settings.dropout,
            plain_last=True
        )
        strategy = MLPScorer(mlp)
    elif settings.type == "dot_product":
        strategy = DotProductScorer()
    else:
        raise ValueError(f"Unsupported link scorer: {settings.type!r}.")
    return LinkScorer(embedding_dim, strategy)
