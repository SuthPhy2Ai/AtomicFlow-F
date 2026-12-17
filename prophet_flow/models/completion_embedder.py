"""Autonomous remaining-arclength completion embedder for 1-Step & Few-Step Shortcut Flow.

Parameterizes the Markovian completion ratio lam = d / (1 - t) in (0, 1] via
sinusoidal Fourier harmonics plus logarithmic scale log(lam + 1e-4), removing
the 1 / (1 - t) velocity ambiguity across multi-scale re-indexed sub-trajectories.
"""

from __future__ import annotations

import math
from typing import Union

import torch
import torch.nn as nn


def compute_autonomous_completion(
    t: torch.Tensor,
    d: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute autonomous remaining-arclength completion fraction lam = d / (1 - t) in [0, 1]."""
    denom = (1.0 - t).clamp_min(eps)
    return (d / denom).clamp(0.0, 1.0)


def compose_semigroup_completion(
    lam1: Union[float, torch.Tensor],
    lam2: Union[float, torch.Tensor],
) -> Union[float, torch.Tensor]:
    """Exact autonomous semigroup composition: lam_{1 oplus 2} = lam1 + lam2 - lam1 * lam2."""
    res = lam1 + lam2 - lam1 * lam2
    if isinstance(res, torch.Tensor):
        return res.clamp(0.0, 1.0)
    return max(0.0, min(1.0, float(res)))


class CompletionEmbedder(nn.Module):
    """Sinusoidal Fourier + log-horizon MLP embedder for completion ratio lam in [0, 1]."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_frequencies: int = 128,
        max_period: float = 1000.0,
        log_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies
        self.log_eps = log_eps

        half = num_frequencies
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(0, half, dtype=torch.float32)
            / max(half - 1, 1)
        ) * (2.0 * math.pi * 16.0)
        self.register_buffer("freqs", freqs, persistent=False)

        in_dim = 2 * num_frequencies + 1  # [sin, cos, log(lam + 1e-4)] -> 257
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
        )

    def forward(self, lam: torch.Tensor) -> torch.Tensor:
        """Embed per-graph completion ratio lam of shape (B,) into (B, embed_dim)."""
        if lam.dim() == 0:
            lam = lam.unsqueeze(0)
        lam_f = lam.to(torch.float32).clamp(0.0, 1.0)
        angles = lam_f.unsqueeze(-1) * self.freqs.to(lam_f.device).unsqueeze(0)
        log_feat = torch.log(lam_f + self.log_eps).unsqueeze(-1) / abs(math.log(self.log_eps))
        raw = torch.cat([torch.sin(angles), torch.cos(angles), log_feat], dim=-1)
        param_dtype = self.mlp[0].weight.dtype
        return self.mlp(raw.to(param_dtype))
