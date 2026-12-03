"""Node2Vec settings shared by training and graph preparation."""
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Node2VecSettings(BaseModel):
    """Weighted Node2Vec settings independent of Hydra and file paths.

    walk_length includes the starting road. context_size is the maximum
    radius on either side of a center road, not a fixed window width.
    batch_walks is the number of precomputed walks per optimizer step.
    DataLoader and device settings are supplied separately through the
    shared RuntimeSettings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    embedding_dim: int = Field(default=64, ge=1)
    walk_length: int = Field(default=80, ge=2)
    context_size: int = Field(default=10, ge=1)
    walks_per_node: int = Field(default=100, ge=1)
    num_negative_samples: int = Field(default=5, ge=1)
    negative_sampling_exponent: float = Field(default=0.75, ge=0, allow_inf_nan=False)
    p: Literal[1.0] = 1.0
    q: Literal[1.0] = 1.0
    epochs: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=0.01, gt=0, allow_inf_nan=False)
    batch_walks: int = Field(default=256, ge=1)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)

    def embedding_settings(self) -> dict:
        """Return learning settings used to identify reusable embeddings."""
        return self.model_dump(mode="json")

    @model_validator(mode="after")
    def validate_context_size(self) -> Self:
        if self.context_size >= self.walk_length:
            raise ValueError("context_size must be smaller than walk_length.")
        return self
