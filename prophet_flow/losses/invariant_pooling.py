"""Crystal full-isomorphism-group invariant pooling operator P_inv.

Satisfies exact invariance under:
    G_crystal = O(3) x< T^3 x S_N x GL(3, Z)-supercell replication.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from e3nn import o3


class CrystalInvariantPooler(nn.Module):
    """Extracts O(3)/PBC/Supercell-invariant node and crystal embeddings.

    Given dual-stream MCSD features (node_scalars: (N, C0), node_irreps: (N, D_irr)):
      1. Keeps signed 0e scalars from both streams: (N, C0 + mul_0e)
      2. Computes degree-balanced Wigner-orthogonal L2 norms for l >= 1 (and 0o):
         sigma_{i,c}^{(l)} = sqrt(mean_m (F_{i,c,m}^{(l)})^2 + eps)
      3. Appends intensive log atomic volume log(|det(L_b)| / N_b): (N, 1)
      4. Applies node MLP -> dual intensive pooling:
         mean_pool(N_b) || Boltzmann_attention_pool(N_b) -> (B, 2 * node_proj_dim)
         Identically invariant under k1 x k2 x k3 supercell replication.
    """

    def __init__(
        self,
        irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        node_proj_dim: int = 256,
        include_log_vol_per_atom: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.scalar_dim = int(scalar_dim)
        self.node_proj_dim = int(node_proj_dim)
        self.include_log_vol_per_atom = bool(include_log_vol_per_atom)
        self.eps = float(eps)

        self._signed_0e_slices: list[Tuple[int, int]] = []
        self._norm_slices: list[Tuple[int, int, int, int]] = []
        offset = 0
        signed_dim = 0
        norm_dim = 0
        for mul, ir in self.irreps:
            span = mul * ir.dim
            if ir.l == 0 and ir.p == 1:
                self._signed_0e_slices.append((offset, offset + span))
                signed_dim += span
            else:
                self._norm_slices.append((offset, offset + span, mul, ir.dim))
                norm_dim += mul
            offset += span

        vol_dim = 1 if self.include_log_vol_per_atom else 0
        self.node_inv_dim = self.scalar_dim + signed_dim + norm_dim + vol_dim
        self.graph_out_dim = 2 * self.node_proj_dim

        self.node_mlp = nn.Sequential(
            nn.Linear(self.node_inv_dim, self.node_proj_dim),
            nn.LayerNorm(self.node_proj_dim),
            nn.SiLU(),
            nn.Linear(self.node_proj_dim, self.node_proj_dim),
            nn.LayerNorm(self.node_proj_dim),
        )
        self.att_logits = nn.Linear(self.node_proj_dim, 1)

    def extract_node_invariants(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        batch: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Returns O(3)- and supercell-invariant node descriptors u_i: (N, D_u)."""
        n_atoms = node_scalars.shape[0]
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if n_atoms > 0 else 0

        s_f32 = node_scalars.to(torch.float32)
        irr_f32 = node_irreps.to(torch.float32)

        parts = [s_f32]
        for start, end in self._signed_0e_slices:
            parts.append(irr_f32[:, start:end])

        for start, end, mul, ir_dim in self._norm_slices:
            block = irr_f32[:, start:end].view(n_atoms, mul, ir_dim)
            rms = torch.sqrt(torch.mean(block * block, dim=-1) + self.eps)
            parts.append(rms)

        if self.include_log_vol_per_atom:
            if cell is not None and num_graphs > 0:
                counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)
                det = torch.abs(torch.linalg.det(cell.to(torch.float32))).clamp(min=1e-6)
                log_vpa = torch.log(det / counts).unsqueeze(-1)
                parts.append(log_vpa[batch])
            else:
                parts.append(torch.zeros((n_atoms, 1), dtype=torch.float32, device=node_scalars.device))

        u_f32 = torch.cat(parts, dim=-1)
        return u_f32.to(node_scalars.dtype)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        batch: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
        num_graphs: Optional[int] = None,
        return_node_invariants: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Pools node features into intensive crystal representations (B, 512)."""
        n_atoms = node_scalars.shape[0]
        if num_graphs is None:
            if cell is not None:
                num_graphs = cell.shape[0]
            else:
                num_graphs = int(batch.max().item()) + 1 if n_atoms > 0 else 0

        u_node = self.extract_node_invariants(
            node_scalars=node_scalars,
            node_irreps=node_irreps,
            batch=batch,
            cell=cell,
            num_graphs=num_graphs,
        )
        if n_atoms == 0 or num_graphs == 0:
            empty_g = torch.zeros(
                (num_graphs, self.graph_out_dim),
                dtype=node_scalars.dtype,
                device=node_scalars.device,
            )
            return (empty_g, u_node) if return_node_invariants else empty_g

        u_tilde = self.node_mlp(u_node)
        u_tilde_f32 = u_tilde.to(torch.float32)

        # 1. Intensive Mean Pooling: (B, D)
        counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(torch.float32)
        u_sum = torch.zeros(
            (num_graphs, self.node_proj_dim), dtype=torch.float32, device=u_tilde.device
        )
        u_sum.scatter_add_(0, batch[:, None].expand_as(u_tilde_f32), u_tilde_f32)
        u_mean = u_sum / counts[:, None]

        # 2. Intensive Boltzmann Soft-Attention Pooling: (B, D)
        logits = self.att_logits(u_tilde).squeeze(-1).to(torch.float32)
        max_logits = torch.full((num_graphs,), -1e30, dtype=torch.float32, device=u_tilde.device)
        max_logits.scatter_reduce_(0, batch, logits, reduce="amax", include_self=True)
        weights = torch.exp(logits - max_logits[batch])

        denom = torch.zeros((num_graphs,), dtype=torch.float32, device=u_tilde.device)
        denom.scatter_add_(0, batch, weights)
        alpha = weights / (denom[batch] + 1e-12)

        u_att = torch.zeros(
            (num_graphs, self.node_proj_dim), dtype=torch.float32, device=u_tilde.device
        )
        u_att.scatter_add_(0, batch[:, None].expand_as(u_tilde_f32), alpha[:, None] * u_tilde_f32)

        h_graph = torch.cat([u_mean, u_att], dim=-1).to(node_scalars.dtype)
        if return_node_invariants:
            return h_graph, u_node
        return h_graph
