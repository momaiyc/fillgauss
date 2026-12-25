"""Concatenate 3DGS, text, and position tokens for the FillGauss conditioner."""
from __future__ import annotations

import torch
import torch.nn as nn


class FeatureConcat(nn.Module):
    """Paper fusion: Concat(3DGS, text, position)."""

    def __init__(self, embed_dim: int = 1024, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim

    @staticmethod
    def _pos_token(position_features: torch.Tensor) -> torch.Tensor:
        if position_features.dim() == 2:
            return position_features.unsqueeze(1)
        if position_features.dim() == 3 and position_features.size(1) == 1:
            return position_features
        if position_features.dim() == 3:
            return position_features[:, :1, :]
        raise ValueError(f"Unexpected position shape: {tuple(position_features.shape)}")

    def forward(
        self,
        gaussian_features: torch.Tensor,
        position_features: torch.Tensor,
        text_features: torch.Tensor = None,
    ) -> torch.Tensor:
        if text_features is None:
            raise ValueError("FillGauss requires text features.")
        pos_token = self._pos_token(position_features)
        return torch.cat([gaussian_features, text_features, pos_token], dim=1)
