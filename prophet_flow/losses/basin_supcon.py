"""Basin-Equivariant Trajectory Supervised Contrastive Loss (L_Basin).

Separates competing polymorph attraction basins of identical composition and
repels GAD saddle/ridge configurations using intrinsic energy progress s_phys.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _gather_tensor_with_local_grad(x: torch.Tensor) -> torch.Tensor:
    """All-gathers tensor across DDP ranks while preserving local autograd graph."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return x
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(x) for _ in range(world_size)]
    dist.all_gather(gathered, x.detach())
    gathered[rank] = x
    return torch.cat(gathered, dim=0)


def _gather_no_grad(x: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return x
    world_size = dist.get_world_size()
    gathered = [torch.zeros_like(x) for _ in range(world_size)]
    dist.all_gather(gathered, x)
    return torch.cat(gathered, dim=0)


class BasinSupConLoss(nn.Module):
    """Weighted Trajectory SupCon with intrinsic thermodynamic temperature tau(s_phys).

    Features:
      - Projection head g_phi: R^512 -> S^{proj_dim - 1} (discarded at inference)
      - Intrinsic physical progress temperature:
            tau(s) = tau_min + (tau_max - tau_min) * (1 - s_phys)^2
        immune to sub-trajectory pseudo-time rescaling.
      - Three-tier negative hardness weighting:
            w_poly = 3.0  (same composition_id, distinct basin_id, non-ridge)
            w_ridge = 2.0 (is_saddle_or_ridge == True)
            w_easy = 1.0  (cross-composition negatives)
    """

    def __init__(
        self,
        in_dim: int = 512,
        hidden_dim: int = 512,
        proj_dim: int = 256,
        tau_min: float = 0.07,
        tau_max: float = 0.15,
        w_poly: float = 3.0,
        w_ridge: float = 2.0,
        w_easy: float = 1.0,
        use_ddp_gather: bool = True,
    ) -> None:
        super().__init__()
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.w_poly = float(w_poly)
        self.w_ridge = float(w_ridge)
        self.w_easy = float(w_easy)
        self.use_ddp_gather = bool(use_ddp_gather)

        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def compute_temperature(self, s_phys: torch.Tensor) -> torch.Tensor:
        """Computes state-dependent temperature tau(s_phys) in [tau_min, tau_max]."""
        s_clamped = torch.clamp(s_phys.to(torch.float32), 0.0, 1.0)
        return self.tau_min + (self.tau_max - self.tau_min) * ((1.0 - s_clamped) ** 2)

    def project(self, h_graph: torch.Tensor) -> torch.Tensor:
        z = self.projector(h_graph)
        return F.normalize(z.to(torch.float32), p=2, dim=-1, eps=1e-8)

    def forward(
        self,
        h_graph: torch.Tensor,
        basin_id: torch.Tensor,
        composition_id: Optional[torch.Tensor] = None,
        s_phys: Optional[torch.Tensor] = None,
        is_saddle_or_ridge: Optional[torch.Tensor] = None,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]] | torch.Tensor:
        """Computes weighted Basin-SupCon loss over batch (and DDP peers if active)."""
        b_local = h_graph.shape[0]
        device = h_graph.device

        if composition_id is None:
            composition_id = torch.arange(b_local, device=device, dtype=torch.long)
        if s_phys is None:
            s_phys = torch.ones((b_local,), device=device, dtype=torch.float32)
        if is_saddle_or_ridge is None:
            is_saddle_or_ridge = torch.zeros((b_local,), device=device, dtype=torch.bool)

        z_local = self.project(h_graph)

        if self.use_ddp_gather:
            z_all = _gather_tensor_with_local_grad(z_local)
            basin_all = _gather_no_grad(basin_id.to(torch.long))
            comp_all = _gather_no_grad(composition_id.to(torch.long))
            s_all = _gather_no_grad(s_phys.to(torch.float32))
            ridge_all = _gather_no_grad(is_saddle_or_ridge.to(torch.bool))
        else:
            z_all = z_local
            basin_all = basin_id.to(torch.long)
            comp_all = composition_id.to(torch.long)
            s_all = s_phys.to(torch.float32)
            ridge_all = is_saddle_or_ridge.to(torch.bool)

        total_b = z_all.shape[0]
        if total_b <= 1:
            zero = z_local.sum() * 0.0
            stats = {"basin_valid_anchors": 0.0, "basin_num_poly_neg": 0.0}
            return (zero, stats) if return_stats else zero

        tau = self.compute_temperature(s_all)  # (M,)
        tau_pair = torch.sqrt(tau[:, None] * tau[None, :]).clamp(min=1e-4)  # (M, M)

        sim = torch.matmul(z_all, z_all.transpose(0, 1)) / tau_pair  # (M, M)
        eye = torch.eye(total_b, dtype=torch.bool, device=device)

        # Positive pairs: distinct samples, same basin, neither is a saddle/ridge state
        non_ridge_pair = (~ridge_all[:, None]) & (~ridge_all[None, :])
        pos_mask = (basin_all[:, None] == basin_all[None, :]) & non_ridge_pair & (~eye)

        # Negative pairs: distinct basin OR saddle/ridge decoy (never self)
        neg_mask = (~pos_mask) & (~eye)

        # Tiered negative weights: w_easy=1.0, w_ridge=2.0, w_poly=3.0
        same_comp = comp_all[:, None] == comp_all[None, :]
        diff_basin = basin_all[:, None] != basin_all[None, :]
        poly_neg_mask = same_comp & diff_basin & (~ridge_all[None, :]) & (~eye)
        ridge_neg_mask = ridge_all[None, :] & (~eye)

        neg_weights = torch.full((total_b, total_b), self.w_easy, dtype=torch.float32, device=device)
        neg_weights = torch.where(ridge_neg_mask, torch.full_like(neg_weights, self.w_ridge), neg_weights)
        neg_weights = torch.where(poly_neg_mask, torch.full_like(neg_weights, self.w_poly), neg_weights)
        neg_weights = torch.where(neg_mask, neg_weights, torch.zeros_like(neg_weights))

        pos_counts = pos_mask.sum(dim=1)
        valid_anchors = (~ridge_all) & (pos_counts > 0)

        if not valid_anchors.any():
            zero = z_local.sum() * 0.0
            stats = {
                "basin_valid_anchors": 0.0,
                "basin_num_poly_neg": float(poly_neg_mask.sum().item()),
            }
            return (zero, stats) if return_stats else zero

        # For each positive pair (i, p), denominator is exp(sim_{i,p}) + sum_{k in N(i)} w_{i,k} exp(sim_{i,k})
        # Use row-wise max shift for exact float32 numerical stability
        row_max = sim.masked_fill(eye, -1e30).max(dim=1, keepdim=True).values.detach()
        sim_shifted = sim - row_max

        weighted_neg_sum = torch.sum(neg_weights * torch.exp(sim_shifted), dim=1, keepdim=True)  # (M, 1)
        pos_exp = torch.exp(sim_shifted)  # (M, M)
        log_denom = torch.log(pos_exp + weighted_neg_sum + 1e-12)  # (M, M)
        log_prob = sim_shifted - log_denom  # (M, M)

        anchor_loss = -torch.sum(log_prob * pos_mask.to(torch.float32), dim=1) / pos_counts.clamp(min=1).to(torch.float32)
        loss = anchor_loss[valid_anchors].mean()

        if return_stats:
            stats = {
                "basin_valid_anchors": float(valid_anchors.sum().item()),
                "basin_num_poly_neg": float(poly_neg_mask.sum().item()),
                "basin_mean_tau": float(tau.mean().item()),
            }
            return loss, stats
        return loss
