import math
import torch
import torch.nn as nn

from stage2.common import (
    load_ply,
    preprocess_gaussian,
    normalize_position,
    GaussianEncoder,
    retrieve_timesteps,
)


class PositionEncoder(nn.Module):
    """Position encoder with NeRF-style frequency encoding."""

    def __init__(
        self,
        num_frequencies: int = 10,
        input_dim: int = 63,
        hidden_dims: list = [256, 512],
        output_dim: int = 1024,
    ):
        super().__init__()
        self.num_frequencies = num_frequencies

        freq_dim = 3 + 3 * 2 * num_frequencies
        assert freq_dim == input_dim, f"Expected input_dim={freq_dim}, got {input_dim}"

        layers = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, output_dim))

        self.mlp = nn.Sequential(*layers)

        freqs = 2.0 ** torch.arange(num_frequencies).float()
        self.register_buffer("freqs", freqs)

    def frequency_encoding(self, p: torch.Tensor) -> torch.Tensor:
        squeeze_batch = False
        if p.dim() == 1:
            p = p.unsqueeze(0)
            squeeze_batch = True

        batch_size = p.shape[0]
        p_scaled = p.unsqueeze(-1) * self.freqs.view(1, 1, -1) * math.pi
        sin_enc = torch.sin(p_scaled)
        cos_enc = torch.cos(p_scaled)
        enc = torch.stack([sin_enc, cos_enc], dim=-1)
        enc = enc.view(batch_size, 3, -1)
        enc = enc.view(batch_size, -1)
        encoded = torch.cat([enc, p], dim=-1)

        if squeeze_batch:
            encoded = encoded.squeeze(0)

        return encoded

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        encoded = self.frequency_encoding(position)
        return self.mlp(encoded)
