"""Dispersive Flow Regularization (L_Disp, inspired by Wang & He 2025).

Zero-parameter, zero-extra-forward-pass repulsive regularizer acting directly on
unprojected intermediate student representations with:
  1. Graph-level false-negative masking (basin_i != basin_j) -> zero conflict with L_Basin
  2. Node-level Wyckoff symmetry-safe coordination masking -> prevents over-smoothing
     without breaking crystallographic Wyckoff equivalence.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .basin_supcon import _gather_no_grad, _gather_tensor_with_local_grad


def compute_effective_rank(features: torch.Tensor, eps: float = 1e-12) -> float:
    """Computes exponential spectral entropy exp(H(sigma)) of centered features."""
    with torch.no_grad():
        x = features.detach().to(torch.float32)
        if x.shape[0] <= 1:
            return 1.0
        x = x - x.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(x)
        p = (sv * sv)
        total = p.sum()
        if total <= eps:
            return 1.0
        p = p / total
        entropy = -torch.sum(p * torch.log(p + eps))
        return float(torch.exp(entropy).item())


class DispersiveFlowLoss(nn.Module):
    """Dual-scale Basin-Masked & Wyckoff-Safe Dispersive Regularization."""

    def __init__(
        self,
        tau_disp: float = 0.5,
        node_weight: float = 0.5,
        max_sampled_nodes: int = 256,
        wyckoff_tol: float = 1e-2,
        use_ddp_gather: bool = True,
    ) -> None:
        super().__init__()
        self.tau_disp = float(tau_disp)
        self.node_weight = float(node_weight)
        self.max_sampled_nodes = int(max_sampled_nodes)
        self.wyckoff_tol = float(wyckoff_tol)
        self.use_ddp_gather = bool(use_ddp_gather)

    @staticmethod
    def _masked_gaussian_logsumexp(
        x_norm: torch.Tensor, valid_mask: torch.Tensor, tau: float
    ) -> torch.Tensor:
        """Computes log(mean_{(i,j) in valid} exp(-||x_i - x_j||_2^2 / tau))."""
        num_valid = valid_mask.sum()
        if num_valid == 0:
            return x_norm.sum() * 0.0
        # ||x_i - x_j||_2^2 = 2 - 2 <x_i, x_j> for unit vectors
        sim = torch.matmul(x_norm, x_norm.transpose(0, 1))
        sq_dist = torch.clamp(2.0 - 2.0 * sim, min=0.0)
        logits = -sq_dist / tau
        valid_logits = logits[valid_mask]
        return torch.logsumexp(valid_logits, dim=0) - torch.log(num_valid.to(torch.float32))

    @torch.no_grad()
    def _compute_wyckoff_distinct_mask(
        self,
        species_sub: torch.Tensor,
        u_sub_detached: torch.Tensor,
        coord_fp_sub: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns True for atom pairs (u, v) that are NOT Wyckoff symmetry-equivalent."""
        m = species_sub.shape[0]
        diff_species = species_sub[:, None] != species_sub[None, :]
        ref_fp = coord_fp_sub if coord_fp_sub is not None else F.normalize(u_sub_detached, p=2, dim=-1, eps=1e-8)
        fp_dist = torch.cdist(ref_fp.to(torch.float32), ref_fp.to(torch.float32), p=2)
        diff_env = fp_dist > self.wyckoff_tol
        eye = torch.eye(m, dtype=torch.bool, device=species_sub.device)
        return (diff_species | diff_env) & (~eye)

    def forward(
        self,
        h_graph: torch.Tensor,
        u_node: Optional[torch.Tensor] = None,
        basin_id: Optional[torch.Tensor] = None,
        species: Optional[torch.Tensor] = None,
        coord_fingerprint: Optional[torch.Tensor] = None,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]] | torch.Tensor:
        """Computes L_Disp = L_Disp_graph + node_weight * L_Disp_node."""
        h_norm_local = F.normalize(h_graph.to(torch.float32), p=2, dim=-1, eps=1e-8)

        if self.use_ddp_gather:
            h_norm = _gather_tensor_with_local_grad(h_norm_local)
            basin_all = _gather_no_grad(basin_id.to(torch.long)) if basin_id is not None else None
        else:
            h_norm = h_norm_local
            basin_all = basin_id.to(torch.long) if basin_id is not None else None

        b_tot = h_norm.shape[0]
        eye_g = torch.eye(b_tot, dtype=torch.bool, device=h_norm.device)
        if basin_all is not None:
            graph_mask = (basin_all[:, None] != basin_all[None, :]) & (~eye_g)
        else:
            graph_mask = ~eye_g

        loss_graph = self._masked_gaussian_logsumexp(h_norm, graph_mask, self.tau_disp)

        loss_node = h_norm_local.sum() * 0.0
        if self.node_weight > 0.0 and u_node is not None and u_node.shape[0] > 1:
            n_atoms = u_node.shape[0]
            if n_atoms > self.max_sampled_nodes:
                perm = torch.randperm(n_atoms, device=u_node.device)[: self.max_sampled_nodes]
                u_sub = u_node[perm]
                sp_sub = species[perm] if species is not None else None
                fp_sub = coord_fingerprint[perm] if coord_fingerprint is not None else None
            else:
                u_sub = u_node
                sp_sub = species
                fp_sub = coord_fingerprint

            u_sub_norm = F.normalize(u_sub.to(torch.float32), p=2, dim=-1, eps=1e-8)
            if sp_sub is not None:
                node_mask = self._compute_wyckoff_distinct_mask(
                    sp_sub, u_sub.detach(), coord_fp_sub=fp_sub
                )
            else:
                m = u_sub_norm.shape[0]
                node_mask = ~torch.eye(m, dtype=torch.bool, device=u_sub.device)

            loss_node = self._masked_gaussian_logsumexp(u_sub_norm, node_mask, self.tau_disp)

        total_loss = loss_graph + self.node_weight * loss_node

        if return_stats:
            stats = {
                "disp_graph_loss": float(loss_graph.detach().item()),
                "disp_node_loss": float(loss_node.detach().item()),
                "effective_rank_graph": compute_effective_rank(h_graph),
            }
            return total_loss, stats
        return total_loss
