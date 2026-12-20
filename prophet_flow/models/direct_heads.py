"""Autograd-free direct O(3)-equivariant crystal flow output heads.

Provides:
  1. DirectVelocityXHead: (s, F, cond) -> zero-CoM 1x1o Cartesian chord vector w_cart (N, 3)
  2. DirectStrainVelocityHead: size-intensive softmax attention pooling over 0e + 2e ->
     exact Sym(3) log-metric strain velocity w_strain (B, 3, 3) via CartesianTensor("ij=ji")
  3. AuxEnergyHead: 1x0e per-atom scalar readout warm-started from Prophet.readout -> (B,) eV/atom
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from e3nn import o3
from e3nn.io import CartesianTensor

from prophet_flow._vendor.prophet.layer_norm import RMSLayerNorm
from prophet_flow._vendor.prophet.model import EQFFN

from prophet_flow.manifold.crystal_quotient import project_zero_com, scatter_mean_atoms


class DirectVelocityXHead(nn.Module):
    """Predicts zero-CoM Cartesian displacement vector w_cart (N, 3) of irrep 1x1o."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        vec_channels: int = 96,
        init_out_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.vec_channels = vec_channels

        self.norm_irr = RMSLayerNorm(
            irreps=self.hidden_irreps,
            centering=False,
            std_balance_degrees=True,
        )
        self.eq_ffn = EQFFN(self.hidden_irreps)

        vec_irreps = o3.Irreps(f"{vec_channels}x1o")
        self.lin_vec_in = o3.Linear(self.hidden_irreps, vec_irreps)
        self.scalar_gate = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, vec_channels),
        )
        self.lin_vec_out = o3.Linear(vec_irreps, o3.Irreps("1x1o"))
        with torch.no_grad():
            self.lin_vec_out.weight.mul_(init_out_scale)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Return zero-CoM 1x1o Cartesian vector w_cart of shape (N, 3)."""
        N = node_scalars.shape[0]
        # o3.Linear and RMSLayerNorm run cleanly in parameter dtype (fp32)
        p_dtype = self.scalar_gate[0].weight.dtype
        orig_dtype = node_scalars.dtype
        s_in = node_scalars.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)

        irr_norm = self.norm_irr(irr_in)
        s_ffn, irr_ffn = self.eq_ffn(s_in, irr_norm)

        vec_feat = self.lin_vec_in(irr_ffn).view(N, self.vec_channels, 3)
        gates = self.scalar_gate(torch.cat([s_ffn, c_in], dim=-1)).unsqueeze(-1)  # (N, C_v, 1)
        vec_gated = (vec_feat * gates).reshape(N, self.vec_channels * 3)
        raw_w = self.lin_vec_out(vec_gated)  # (N, 3)

        return project_zero_com(raw_w, batch=batch, num_graphs=num_graphs).to(orig_dtype)


class DirectStrainVelocityHead(nn.Module):
    """Predicts O(3)-equivariant (0e + 2e) symmetric strain velocity w_strain (B, 3, 3).

    Uses graph-wise softmax attention pooling so replicating a crystal into a
    2x2x2 supercell preserves exact equality of w_strain to machine precision.
    """

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        strain_channels: int = 64,
        init_out_scale: float = 0.01,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.strain_channels = strain_channels

        self.norm_irr = RMSLayerNorm(
            irreps=self.hidden_irreps,
            centering=False,
            std_balance_degrees=True,
        )
        mid_irreps = o3.Irreps(f"{strain_channels}x0e + {strain_channels}x2e")
        self.lin_strain_in = o3.Linear(self.hidden_irreps, mid_irreps)

        # Scalar context generates 0e channel gates (C for 0e + C for 2e) + scalar bias ONLY on 0e
        self.ctx_mlp = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, 3 * strain_channels),
        )
        # Supercell-invariant per-node scalar attention logit
        self.attn_mlp = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim // 2),
            nn.SiLU(),
            nn.Linear(scalar_dim // 2, 1),
        )

        ct_sym = CartesianTensor("ij=ji")  # exact 1x0e + 1x2e
        self.lin_strain_out = o3.Linear(mid_irreps, o3.Irreps(str(ct_sym)))
        with torch.no_grad():
            self.lin_strain_out.weight.mul_(init_out_scale)
            basis_6x3x3 = ct_sym.to_cartesian(torch.eye(6, dtype=torch.float64)).to(torch.float32)
        self.register_buffer("sym_basis", basis_6x3x3, persistent=True)

    @staticmethod
    def _graph_softmax(logits: torch.Tensor, batch: torch.Tensor, B: int) -> torch.Tensor:
        """Numerically stable per-graph softmax over atoms (strictly supercell-invariant when summed)."""
        logits64 = logits.to(torch.float64)
        max_per_g = torch.full((B, 1), -1e30, dtype=torch.float64, device=logits.device)
        max_per_g.scatter_reduce_(0, batch.unsqueeze(-1), logits64, reduce="amax", include_self=True)
        shifted = logits64 - max_per_g.index_select(0, batch)
        exp_w = torch.exp(shifted)
        denom = torch.zeros((B, 1), dtype=torch.float64, device=logits.device)
        denom.index_add_(0, batch, exp_w)
        return (exp_w / denom.index_select(0, batch).clamp_min(1e-30)).to(logits.dtype)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Return symmetric 3x3 strain tensor w_strain of shape (B, 3, 3)."""
        N = node_scalars.shape[0]
        B = int(num_graphs) if num_graphs is not None else (int(batch.max().item()) + 1 if N > 0 else 0)
        orig_dtype = node_scalars.dtype
        p_dtype = self.ctx_mlp[0].weight.dtype

        s_in = node_scalars.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)
        sc = torch.cat([s_in, c_in], dim=-1)

        mid = self.lin_strain_in(self.norm_irr(irr_in))  # (N, C*1 + C*5)
        C = self.strain_channels
        mid_0e = mid[:, :C]  # (N, C)
        mid_2e = mid[:, C:].view(N, C, 5)  # (N, C, 5)

        ctx = self.ctx_mlp(sc)
        g_0e, b_0e, g_2e = ctx[:, :C], ctx[:, C : 2 * C], ctx[:, 2 * C :]
        mod_0e = mid_0e * (1.0 + g_0e) + b_0e
        mod_2e = (mid_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(N, C * 5)
        node_feat = torch.cat([mod_0e, mod_2e], dim=-1)  # (N, 6*C)

        attn_w = self._graph_softmax(self.attn_mlp(sc), batch, B)  # (N, 1)
        pooled = torch.zeros((B, 6 * C), dtype=torch.float64, device=s_in.device)
        pooled.index_add_(0, batch, (attn_w * node_feat).to(torch.float64))
        pooled = pooled.to(p_dtype)

        coeff_6 = self.lin_strain_out(pooled)  # (B, 6) in 1x0e + 1x2e
        work_dt = torch.float64 if coeff_6.dtype == torch.float64 else torch.float32
        w_strain = torch.einsum("bc,cij->bij", coeff_6.to(work_dt), self.sym_basis.to(work_dt))
        w_strain = 0.5 * (w_strain + w_strain.transpose(-1, -2))
        return w_strain.to(orig_dtype)


class AuxEnergyHead(nn.Module):
    """Lightweight 257-param scalar per-atom energy readout warm-started from Prophet."""

    def __init__(
        self,
        scalar_dim: int = 256,
        n_species: int = 89,
        shift: float = 0.0,
        scale: float = 1.0,
        atom_energies: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.readout = o3.Linear(o3.Irreps(f"{scalar_dim}x0e"), o3.Irreps("1x0e"))
        self.shift = float(shift)
        self.scale = float(scale)
        init_ae = (
            torch.tensor(atom_energies, dtype=torch.float32)
            if atom_energies is not None
            else torch.zeros(n_species, dtype=torch.float32)
        )
        self.register_buffer("atom_energies", init_ae, persistent=True)

    def forward(
        self,
        node_scalars: torch.Tensor,
        species: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Return predicted per-atom total energy per crystal, shape (B,) in eV/atom."""
        orig_dtype = node_scalars.dtype
        p_dtype = self.readout.weight.dtype
        e_node = self.readout(node_scalars.to(p_dtype))[:, 0]
        e_node = e_node * self.scale + self.shift + self.atom_energies[species].to(p_dtype)
        e_graph = scatter_mean_atoms(e_node.unsqueeze(-1), batch=batch, num_graphs=num_graphs).squeeze(-1)
        return e_graph.to(orig_dtype)
