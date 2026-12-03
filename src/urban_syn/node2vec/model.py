"""Skip-gram model for weighted Node2Vec with baseline-aligned negative sampling.

The forward interface follows PyG Node2Vec. The two-table initialization and
loss follow the NYC adaptation's train_road_embed.py rather than PyG's
shared-table window loss. See LICENSE.PyG for the retained PyG attribution.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Embedding
from torch.nn import functional as F


class WeightedNode2Vec(torch.nn.Module):
    """Learn separate center and context road embeddings using skip-gram.

    Parameters
    ----------
    num_nodes : int
        Number of roads in the Reduced UTGraph.
    embedding_dim : int
        Width of each embedding table.
    device : torch.device or str
        Device on which the two tables are trained.

    Notes
    -----
    Both tables use sparse gradients for SparseAdam. Only the center table
    is exported as the downstream GNN node features. Walks and pair sampling
    are handled separately, so this model does not own the graph or corpus.
    """

    def __init__(self, num_nodes: int, embedding_dim: int, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.center_embedding = Embedding(num_nodes, embedding_dim, sparse=True, dtype=torch.float32).to(device)
        self.context_embedding = Embedding(num_nodes, embedding_dim, sparse=True, dtype=torch.float32).to(device)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize center vectors uniformly and context vectors to zero."""
        bound = 0.5 / self.embedding_dim
        torch.nn.init.uniform_(self.center_embedding.weight, -bound, bound)
        torch.nn.init.zeros_(self.context_embedding.weight)

    def forward(self, batch: Tensor | None = None) -> Tensor:
        """Return the center embedding table or rows for the supplied node indices."""
        embeddings = self.center_embedding.weight
        return embeddings if batch is None else embeddings[batch]

    def loss(self, centers: Tensor, contexts: Tensor, negatives: Tensor) -> Tensor:
        """Compute mean skip-gram loss over P positive pairs and K negatives each.

        Parameters
        ----------
        centers, contexts : Tensor
            Long tensors of shape [P] containing valid node indices.
        negatives : Tensor
            Long tensor of shape [P, K] containing negative context indices.

        Returns
        -------
        Tensor
            Scalar loss. Negative log-sigmoid terms are summed per positive
            pair, not averaged independently over all negative samples.
        """
        u = self.center_embedding(centers)
        v = self.context_embedding(contexts)
        negative_vectors = self.context_embedding(negatives)
        positive_score = F.logsigmoid((u * v).sum(dim=-1))
        negative_score = F.logsigmoid(
            -torch.bmm(negative_vectors, u.unsqueeze(-1)).squeeze(-1)
        ).sum(dim=-1)
        return -(positive_score + negative_score).mean()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.num_nodes}, {self.embedding_dim})"
