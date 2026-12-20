"""Isolated V3.0 Pure-Student Near-Equilibrium Micro-Refiner Architecture.

Implements `V30MicroRefinerModel` — Stage-2 of the Coarse-to-Fine Pure-Student
(`K=2 Macro-Jump` -> `K=2 Micro-Refiner`, 0 Teacher FIRE steps!) crystal relaxer:
  1. Depth-strided MCSD equivariant backbone warm-started from `prophet-oame-mbd.pt`
     (100% compatible with both GPU `openequivariance` kernel and pure-CPU `e3nn`);
  2. Explicit equivariant auxiliary/internal physics heads (`pred_forces` in eV/A of
     irrep `1x1o` with zero-CoM Newton-3rd-law projection, and `pred_stress` in eV/A^3
     of irrep `1x0e + 1x2e -> Sym(3)`) trained via teacher force/stress distillation;
  3. Optional Zero-Init Reversal-Even Coordination-Normalized `PairwiseEdgeSpringHead`
     (`enable_edge_spring=True`, `< 70K` params, `0` extra steps) diagonalizing stiff
     covalent bond vs soft tilt Hessian conditioning directly along pairwise edge vectors;
  4. Learned Quasi-Newton Force/Stress-Conditioned Micro-Step Heads with:
     - Strict zero-initialized output projections (`w_cart == 0`, `w_strain == 0` at
       Step 0 -> guaranteed non-degradation of upstream Macro-Jump / Cycle-02 warm-start);
     - Smooth O(3)-equivariant & supercell-intensive radial/Frobenius `tanh` trust
       regions (`max_i ||w_cart_i||_2 < max_disp_A`, `||w_strain_b||_F < max_strain`).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from ase.data import covalent_radii as _ASE_COVALENT_RADII
from e3nn import o3
from e3nn.io import CartesianTensor

from prophet_flow._vendor.prophet.layer_norm import RMSLayerNorm
from prophet_flow._vendor.prophet.model import (
    EQFFN,
    GaussianSmearing,
    ScalarMLP,
    bessel_basis,
    polynomial_cutoff,
    resolve_use_kernel,
    scatter,
)

from prophet_flow.manifold.crystal_quotient import (
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step
from prophet_flow.models.completion_embedder import CompletionEmbedder
from prophet_flow.models.direct_heads import AuxEnergyHead
from prophet_flow.models.mcsd_flow_backbone import (
    DEFAULT_PROPHET_CKPT,
    ProphetFlowBlock,
    ProphetFlowModel,
    build_pbc_radius_graph,
)

EV_PER_A3_TO_GPA = 160.21766208


def _graph_softmax(logits: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Supercell-intensive numerically stable per-graph softmax over atoms."""
    logits64 = logits.to(torch.float64)
    max_per_g = torch.full((num_graphs, 1), -1e30, dtype=torch.float64, device=logits.device)
    max_per_g.scatter_reduce_(0, batch.unsqueeze(-1), logits64, reduce="amax", include_self=True)
    shifted = logits64 - max_per_g.index_select(0, batch)
    exp_w = torch.exp(shifted)
    denom = torch.zeros((num_graphs, 1), dtype=torch.float64, device=logits.device)
    denom.index_add_(0, batch, exp_w)
    return (exp_w / denom.index_select(0, batch).clamp_min(1e-30)).to(logits.dtype)


class EquivariantForceDistillHead(nn.Module):
    """Predicts zero-CoM per-atom forces `pred_forces` (N, 3) in eV/A (`1x1o`) without autograd."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        vec_channels: int = 96,
        init_out_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.vec_channels = int(vec_channels)

        self.norm_irr = RMSLayerNorm(
            irreps=self.hidden_irreps,
            centering=False,
            std_balance_degrees=True,
        )
        self.eq_ffn = EQFFN(self.hidden_irreps)

        vec_irreps = o3.Irreps(f"{self.vec_channels}x1o")
        self.lin_vec_in = o3.Linear(self.hidden_irreps, vec_irreps)
        self.scalar_gate = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, self.vec_channels),
        )
        self.lin_force_out = o3.Linear(vec_irreps, o3.Irreps("1x1o"))
        with torch.no_grad():
            self.lin_force_out.weight.mul_(float(init_out_scale))

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (pred_forces: (N, 3), force_gated_1o: (N, C_v, 3), s_ffn: (N, C_0))."""
        N = node_scalars.shape[0]
        p_dtype = self.scalar_gate[0].weight.dtype
        s_in = node_scalars.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)

        irr_norm = self.norm_irr(irr_in)
        s_ffn, irr_ffn = self.eq_ffn(s_in, irr_norm)

        vec_feat = self.lin_vec_in(irr_ffn).view(N, self.vec_channels, 3)
        gates = self.scalar_gate(torch.cat([s_ffn, c_in], dim=-1)).unsqueeze(-1)
        force_gated_1o = vec_feat * gates  # (N, C_v, 3)
        raw_f = self.lin_force_out(force_gated_1o.reshape(N, self.vec_channels * 3))
        pred_forces = project_zero_com(raw_f, batch=batch, num_graphs=num_graphs)
        return pred_forces, force_gated_1o, s_ffn


class EquivariantStressDistillHead(nn.Module):
    """Predicts O(3)-equivariant Cauchy stress `pred_stress` (B, 3, 3) in eV/A^3 (`0e+2e -> Sym(3)`)."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        strain_channels: int = 64,
        init_out_scale: float = 0.008,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.strain_channels = int(strain_channels)
        self.scalar_dim = int(scalar_dim)

        self.norm_irr = RMSLayerNorm(
            irreps=self.hidden_irreps,
            centering=False,
            std_balance_degrees=True,
        )
        mid_irreps = o3.Irreps(f"{self.strain_channels}x0e + {self.strain_channels}x2e")
        self.lin_stress_in = o3.Linear(self.hidden_irreps, mid_irreps)

        self.ctx_mlp = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, 3 * self.strain_channels),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim, scalar_dim // 2),
            nn.SiLU(),
            nn.Linear(scalar_dim // 2, 1),
        )

        ct_sym = CartesianTensor("ij=ji")
        self.lin_stress_out = o3.Linear(mid_irreps, o3.Irreps(str(ct_sym)))
        with torch.no_grad():
            self.lin_stress_out.weight.mul_(float(init_out_scale))
            basis_6x3x3 = ct_sym.to_cartesian(torch.eye(6, dtype=torch.float64)).to(torch.float32)
        self.register_buffer("sym_basis", basis_6x3x3, persistent=True)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (pred_stress: (B,3,3), coeff_6: (B,6), pooled_0e2e: (B,6*C), pooled_s: (B,C0))."""
        N = node_scalars.shape[0]
        p_dtype = self.ctx_mlp[0].weight.dtype
        s_in = node_scalars.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)
        sc = torch.cat([s_in, c_in], dim=-1)

        mid = self.lin_stress_in(self.norm_irr(irr_in))
        C = self.strain_channels
        mid_0e = mid[:, :C]
        mid_2e = mid[:, C:].view(N, C, 5)

        ctx = self.ctx_mlp(sc)
        g_0e, b_0e, g_2e = ctx[:, :C], ctx[:, C : 2 * C], ctx[:, 2 * C :]
        mod_0e = mid_0e * (1.0 + g_0e) + b_0e
        mod_2e = (mid_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(N, C * 5)
        node_feat = torch.cat([mod_0e, mod_2e], dim=-1)  # (N, 6*C)

        attn_w = _graph_softmax(self.attn_mlp(sc), batch, num_graphs)  # (N, 1)
        pooled_0e2e = torch.zeros((num_graphs, 6 * C), dtype=torch.float64, device=s_in.device)
        pooled_0e2e.index_add_(0, batch, (attn_w * node_feat).to(torch.float64))
        pooled_0e2e = pooled_0e2e.to(p_dtype)

        pooled_s = torch.zeros((num_graphs, self.scalar_dim), dtype=torch.float64, device=s_in.device)
        pooled_s.index_add_(0, batch, (attn_w * s_in).to(torch.float64))
        pooled_s = pooled_s.to(p_dtype)

        coeff_6 = self.lin_stress_out(pooled_0e2e)  # (B, 6) in 1x0e + 1x2e
        work_dt = torch.float64 if coeff_6.dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            pred_stress = torch.einsum("bc,cij->bij", coeff_6.to(work_dt), self.sym_basis.to(work_dt))
            pred_stress = 0.5 * (pred_stress + pred_stress.transpose(-1, -2))
        return pred_stress.to(p_dtype), coeff_6, pooled_0e2e, pooled_s


class PairwiseEdgeSpringHead(nn.Module):
    """Zero-init shift-safe reversal-even pairwise bond-spring preconditioner (`< 70K` params, `0` extra steps).

    Feeds strictly reversal-even PBC multigraph invariants of each directed edge `e = (s -> r, +S)`
    (`r_e = (f_s - f_r + S) @ L`, `r_hat_e = r_e / d_e`):
      1. `edge_scalars_even`: symmetric stem/backbone edge scalar features (`es_e` + `s_ffn[s] + s_ffn[r]`),
      2. `f_par_e = <F_s - F_r, r_hat_e>`: product of two reversal-odd polar `1o` vectors -> identically
         reversal-even under `(s, r, +S) <-> (r, s, -S)` and O(3)-invariant (`det Q = +/-1`),
      3. `|f_par_e|`, `asinh(f_par_e)`, `log1p(||F_s||) + log1p(||F_r||)`, `d_e / cutoff`, and
         dimensionless covalent bond ratio `rho_e = d_e / (r_cov[s] + r_cov[r])`.
    Dividing by symmetric smooth coordination degree `sqrt(z_s * z_r)` (`z_i = 1 + sum_{e: r_e=i} env_e`)
    yields exact Newton-3rd-law zero-CoM (`sum_{i in b} du_i == 0` including periodic self-images `s=r, S!=0`),
    exact O(3) equivariance, and exact 2x2x2 supercell invariance, while `out_proj` is zero-initialized
    for bit-identical Step-0 warm-start from `V3.0 Cycle 02`.
    """

    def __init__(
        self,
        scalar_dim: int = 256,
        cond_dim: int = 256,
        hidden_dim: int = 128,
        cutoff: float = 4.5,
        polynomial_p: float = 6.0,
        enable_secant_memory: bool = False,
        secant_gamma_bb: float = 0.02,
    ) -> None:
        super().__init__()
        self.scalar_dim = int(scalar_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)
        self.polynomial_p = float(polynomial_p)
        self.enable_secant_memory = bool(enable_secant_memory)
        self.secant_gamma_bb = float(secant_gamma_bb)

        self.node_proj = nn.Linear(scalar_dim + cond_dim, hidden_dim, bias=False)
        self.edge_proj = nn.Linear(scalar_dim, hidden_dim, bias=False)
        # 6 scalar physics invariants: [f_par, |f_par|, asinh(f_par), log_f_sum, d_norm, rho_cov]
        self.phys_proj = nn.Linear(6, hidden_dim)
        self.in_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()

        if self.enable_secant_memory:
            # 6 reversal-even smooth signed Step-1 -> Step-2 bond secant invariants:
            # [delta_d_21, du_par_1, df_par_21, asinh(df_par_21), c_bb_asinh, overshoot_asinh]
            self.sec_phys_proj = nn.Linear(6, hidden_dim)
            self.sec_mlp = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
            self.sec_out_proj = nn.Linear(hidden_dim, 1)
            with torch.no_grad():
                self.sec_out_proj.weight.zero_()
                self.sec_out_proj.bias.zero_()

    def forward(
        self,
        s_ffn: torch.Tensor,
        cond_node: torch.Tensor,
        pred_forces: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        displacements: torch.Tensor,
        edge_scalars_full: torch.Tensor,
        atom_cov_radii: torch.Tensor,
        num_nodes: int,
        prev_displacements: Optional[torch.Tensor] = None,
        delta_u_prev: Optional[torch.Tensor] = None,
        forces_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns zero-CoM O(3)-equivariant pairwise bond-spring displacement `delta_u_edge`: (N, 3)."""
        work_dt = torch.float64 if displacements.dtype == torch.float64 else torch.float32
        if num_nodes == 0 or senders.numel() == 0:
            return torch.zeros((num_nodes, 3), dtype=work_dt, device=s_ffn.device)

        p_dtype = self.out_proj.weight.dtype
        with torch.amp.autocast("cuda", enabled=False):
            disp_w = displacements.to(work_dt)
            disp_sq = torch.sum(disp_w * disp_w, dim=-1)
            d_all = torch.sqrt(disp_sq + 1e-12)
            mask = (disp_sq > 1e-12) & (d_all < self.cutoff)
            if not mask.any():
                return torch.zeros((num_nodes, 3), dtype=work_dt, device=s_ffn.device)

            s_e = senders[mask]
            r_e = receivers[mask]
            disp_e = disp_w[mask]
            d_e = d_all[mask].clamp_min(1e-6)
            r_hat_e = disp_e / d_e.unsqueeze(-1)  # (E_sp, 3): r_s - r_r + S @ L

            env_e = polynomial_cutoff(d_e, self.cutoff, p=self.polynomial_p)  # (E_sp,) C^5 smooth -> 0 at cutoff
            z_deg = torch.ones((num_nodes,), dtype=work_dt, device=s_ffn.device)
            z_deg.index_add_(0, r_e, env_e)
            coord_norm_e = torch.rsqrt(z_deg.index_select(0, s_e) * z_deg.index_select(0, r_e))

            f_w = pred_forces.to(work_dt)
            f_diff = f_w.index_select(0, s_e) - f_w.index_select(0, r_e)
            f_par = torch.sum(f_diff * r_hat_e, dim=-1)  # reversal-even & O(3)-invariant!
            f_mag = torch.sqrt(torch.sum(f_w * f_w, dim=-1) + 1e-12)
            log_f_sum = torch.log1p(f_mag.index_select(0, s_e)) + torch.log1p(f_mag.index_select(0, r_e))

            cov_sum = (atom_cov_radii.to(work_dt).index_select(0, s_e) + atom_cov_radii.to(work_dt).index_select(0, r_e)).clamp_min(0.60)
            rho_cov = d_e / cov_sum

            phys_feat = torch.stack(
                [
                    f_par,
                    torch.sqrt(f_par * f_par + 1e-12),
                    torch.asinh(f_par),
                    log_f_sum,
                    d_e / self.cutoff,
                    rho_cov,
                ],
                dim=-1,
            ).to(p_dtype)

            node_h = self.node_proj(torch.cat([s_ffn.to(p_dtype), cond_node.to(p_dtype)], dim=-1))
            sym_node_h = node_h.index_select(0, s_e) + node_h.index_select(0, r_e)
            es_h = self.edge_proj(edge_scalars_full[mask].to(p_dtype))

            h_e = self.in_mlp(sym_node_h + es_h + self.phys_proj(phys_feat))
            alpha_e = self.out_proj(h_e).squeeze(-1).to(work_dt)  # reversal-even scalar!

            if (
                self.enable_secant_memory
                and prev_displacements is not None
                and delta_u_prev is not None
                and forces_prev is not None
            ):
                prev_disp_e = prev_displacements.to(work_dt)[mask]
                d_prev_e = torch.sqrt(torch.sum(prev_disp_e * prev_disp_e, dim=-1) + 1e-12)
                # Sheet-continuous total bond stretch including both w_cart_1 & w_strain_1!
                delta_d_21 = d_e - d_prev_e

                du1_w = delta_u_prev.to(work_dt)
                du1_diff = du1_w.index_select(0, s_e) - du1_w.index_select(0, r_e)
                du_par_1 = torch.sum(du1_diff * r_hat_e, dim=-1)

                f1_w = forces_prev.to(work_dt)
                f1_diff = f1_w.index_select(0, s_e) - f1_w.index_select(0, r_e)
                f_par_1 = torch.sum(f1_diff * r_hat_e, dim=-1)
                df_par_21 = f_par - f_par_1

                gamma2 = self.secant_gamma_bb * self.secant_gamma_bb
                c_bb = torch.asinh((-delta_d_21 * df_par_21) / (df_par_21 * df_par_21 + gamma2))
                overshoot_e = torch.asinh(f_par * f_par_1)

                sec_feat = torch.stack(
                    [
                        delta_d_21 / 0.05,
                        du_par_1 / 0.05,
                        df_par_21,
                        torch.asinh(df_par_21),
                        c_bb,
                        overshoot_e,
                    ],
                    dim=-1,
                ).to(p_dtype)
                h_sec = self.sec_mlp(sym_node_h + es_h + self.sec_phys_proj(sec_feat))
                alpha_e = alpha_e + self.sec_out_proj(h_sec).squeeze(-1).to(work_dt)

            coeff_e = (alpha_e * coord_norm_e * env_e).unsqueeze(-1)
            msg_vec = coeff_e * r_hat_e  # reversal-odd -> exact pairwise cancellation!
            delta_u = torch.zeros((num_nodes, 3), dtype=work_dt, device=s_ffn.device)
            delta_u.index_add_(0, r_e, msg_vec)
        return delta_u


class ForceConditionedTrustRegionXHead(nn.Module):
    """Zero-init force-preconditioned micro-displacement head with graph-wise radial trust region."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        vec_channels: int = 96,
        max_disp_A: float = 0.50,
        enable_secant_memory: bool = False,
        sec_vec_channels: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.vec_channels = int(vec_channels)
        self.total_vec_channels = 2 * self.vec_channels + 1  # backbone_1o + force_feat_1o + pred_forces
        self.max_disp_A = float(max_disp_A)
        self.enable_secant_memory = bool(enable_secant_memory)
        self.sec_vec_channels = int(sec_vec_channels)
        self.total_sec_channels = self.sec_vec_channels + 4  # sec_backbone_1o + [du_1, dF_21, F_2, F_1]

        self.norm_irr = RMSLayerNorm(
            irreps=self.hidden_irreps,
            centering=False,
            std_balance_degrees=True,
        )
        self.lin_disp_in = o3.Linear(self.hidden_irreps, o3.Irreps(f"{self.vec_channels}x1o"))

        # Scalar preconditioner context: [s_ffn, cond_node, log1p(||F_i||), log1p(smax_gpa), tr_stress_gpa]
        self.precond_gate = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim + 3, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, self.total_vec_channels),
        )
        self.lin_disp_out = o3.Linear(
            o3.Irreps(f"{self.total_vec_channels}x1o"), o3.Irreps("1x1o")
        )
        # Strict zero initialization -> exact identity map at Step 0!
        with torch.no_grad():
            self.lin_disp_out.weight.zero_()

        if self.enable_secant_memory:
            self.lin_sec_1o = o3.Linear(self.hidden_irreps, o3.Irreps(f"{self.sec_vec_channels}x1o"))
            # 6 O(3)-invariant secant scalars + s_ffn + cond_node + stress_invariants_graph(2)
            self.sec_gate_mlp = nn.Sequential(
                nn.Linear(scalar_dim + cond_dim + 2 + 6, scalar_dim),
                nn.LayerNorm(scalar_dim),
                nn.SiLU(),
                nn.Linear(scalar_dim, self.total_sec_channels),
            )
            self.sec_disp_out = o3.Linear(
                o3.Irreps(f"{self.total_sec_channels}x1o"), o3.Irreps("1x1o")
            )
            with torch.no_grad():
                self.sec_disp_out.weight.zero_()

    def forward(
        self,
        s_ffn: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        pred_forces: torch.Tensor,
        force_gated_1o: torch.Tensor,
        stress_invariants_graph: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        delta_u_edge: Optional[torch.Tensor] = None,
        delta_u_prev: Optional[torch.Tensor] = None,
        forces_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns zero-CoM trust-region-bounded w_cart: (N, 3) with max_i ||w_cart_i||_2 < max_disp_A."""
        N = s_ffn.shape[0]
        if N == 0 or num_graphs == 0:
            return torch.zeros((N, 3), dtype=s_ffn.dtype, device=s_ffn.device)

        p_dtype = self.precond_gate[0].weight.dtype
        s_in = s_ffn.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)
        f_pred = pred_forces.to(p_dtype)
        f_feat = force_gated_1o.to(p_dtype)

        irr_norm = self.norm_irr(irr_in)
        disp_1o = self.lin_disp_in(irr_norm).view(N, self.vec_channels, 3)
        combined_1o = torch.cat([disp_1o, f_feat, f_pred.unsqueeze(1)], dim=1)  # (N, 2*C_v + 1, 3)

        f_mag = torch.sqrt(torch.sum(f_pred.to(torch.float32) ** 2, dim=-1, keepdim=True) + 1e-12)
        log_f_mag = torch.log1p(f_mag).to(p_dtype)
        s_inv_node = stress_invariants_graph.to(p_dtype).index_select(0, batch)  # (N, 2)

        gates = self.precond_gate(torch.cat([s_in, c_in, log_f_mag, s_inv_node], dim=-1)).unsqueeze(-1)
        gated_1o = (combined_1o * gates).reshape(N, self.total_vec_channels * 3)
        raw_u = self.lin_disp_out(gated_1o)  # (N, 3)

        delta_u_sec: Optional[torch.Tensor] = None
        if self.enable_secant_memory and delta_u_prev is not None and forces_prev is not None:
            work_sec_dt = torch.float64 if pred_forces.dtype == torch.float64 else torch.float32
            du1_w = delta_u_prev.to(work_sec_dt)
            f1_w = forces_prev.to(work_sec_dt)
            f2_w = pred_forces.to(work_sec_dt)
            df_21_w = f2_w - f1_w

            dot_f2_f1 = torch.asinh(torch.sum(f2_w * f1_w, dim=-1))
            curv_sec = torch.asinh(torch.sum((-df_21_w) * du1_w, dim=-1) / 0.01)
            du1_norm = torch.sqrt(torch.sum(du1_w * du1_w, dim=-1) + 1e-12)
            df21_norm = torch.sqrt(torch.sum(df_21_w * df_21_w, dim=-1) + 1e-12)
            f2_norm = torch.sqrt(torch.sum(f2_w * f2_w, dim=-1) + 1e-12)
            f1_norm = torch.sqrt(torch.sum(f1_w * f1_w, dim=-1) + 1e-12)

            sec_scalars = torch.stack(
                [
                    dot_f2_f1,
                    curv_sec,
                    torch.log1p(du1_norm / 0.02),
                    torch.log1p(df21_norm / 0.05),
                    torch.log1p(f2_norm),
                    torch.log1p(f1_norm),
                ],
                dim=-1,
            ).to(p_dtype)
            sec_bb_1o = self.lin_sec_1o(irr_norm).view(N, self.sec_vec_channels, 3)
            phys_sec_1o = torch.stack(
                [
                    (du1_w / 0.05).to(p_dtype),
                    df_21_w.to(p_dtype),
                    f2_w.to(p_dtype),
                    f1_w.to(p_dtype),
                ],
                dim=1,
            )  # (N, 4, 3) exact 1o polar vectors
            sec_vec_cat = torch.cat([sec_bb_1o, phys_sec_1o], dim=1)  # (N, C_sec + 4, 3)
            sec_gates = self.sec_gate_mlp(
                torch.cat([s_in, c_in, s_inv_node, sec_scalars], dim=-1)
            ).unsqueeze(-1)
            sec_gated = (sec_vec_cat * sec_gates).reshape(N, self.total_sec_channels * 3)
            delta_u_sec = self.sec_disp_out(sec_gated)

        # Zero-CoM projection followed by graph-wise O(3)- & supercell-invariant radial tanh trust region
        work_dt = torch.float64 if raw_u.dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            u_tot = raw_u.to(work_dt)
            if delta_u_edge is not None:
                u_tot = u_tot + delta_u_edge.to(work_dt)
            if delta_u_sec is not None:
                u_tot = u_tot + delta_u_sec.to(work_dt)
            u_centered = project_zero_com(u_tot, batch=batch, num_graphs=num_graphs)
            u_sq = torch.sum(u_centered ** 2, dim=-1)  # (N,)
            max_sq_g = torch.zeros((num_graphs,), dtype=work_dt, device=u_sq.device)
            max_sq_g.scatter_reduce_(0, batch, u_sq, reduce="amax", include_self=True)

            m_g = torch.sqrt(max_sq_g + 1e-12)  # (B,)
            r_max = self.max_disp_A
            eta_g = (r_max / m_g) * torch.tanh(m_g / r_max)  # (B,) == 1.0 as m_g -> 0
            w_cart = u_centered * eta_g.index_select(0, batch).unsqueeze(-1)
        return w_cart.to(p_dtype)


class StressConditionedTrustRegionStrainHead(nn.Module):
    """Zero-init stress-preconditioned micro-strain head with Frobenius trust region."""

    def __init__(
        self,
        scalar_dim: int = 256,
        cond_dim: int = 256,
        strain_channels: int = 64,
        max_strain: float = 0.10,
        enable_secant_memory: bool = False,
        sec_strain_channels: int = 16,
    ) -> None:
        super().__init__()
        self.strain_channels = int(strain_channels)
        self.total_channels = self.strain_channels + 1  # pooled_0e2e + pred_stress_gpa (1x0e + 1x2e)
        self.max_strain = float(max_strain)
        self.enable_secant_memory = bool(enable_secant_memory)
        self.sec_strain_channels = min(int(sec_strain_channels), self.strain_channels)
        self.total_sec_channels = self.sec_strain_channels + 4  # pooled_sub + [d_eps_1, dS_21_gpa, S_2_gpa, S_1_gpa]

        self.ctx_mlp = nn.Sequential(
            nn.Linear(scalar_dim + cond_dim + 3, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, 3 * self.total_channels),
        )

        ct_sym = CartesianTensor("ij=ji")
        mid_irreps = o3.Irreps(f"{self.total_channels}x0e + {self.total_channels}x2e")
        self.lin_strain_out = o3.Linear(mid_irreps, o3.Irreps(str(ct_sym)))
        # Strict zero initialization -> exact identity cell map at Step 0!
        with torch.no_grad():
            self.lin_strain_out.weight.zero_()
            basis_6x3x3 = ct_sym.to_cartesian(torch.eye(6, dtype=torch.float64)).to(torch.float32)
        self.register_buffer("sym_basis", basis_6x3x3, persistent=True)

        if self.enable_secant_memory:
            self.sec_ctx_mlp = nn.Sequential(
                nn.Linear(scalar_dim + cond_dim + 3 + 4, scalar_dim),
                nn.LayerNorm(scalar_dim),
                nn.SiLU(),
                nn.Linear(scalar_dim, 3 * self.total_sec_channels),
            )
            sec_irreps = o3.Irreps(f"{self.total_sec_channels}x0e + {self.total_sec_channels}x2e")
            self.sec_strain_out = o3.Linear(sec_irreps, o3.Irreps(str(ct_sym)))
            with torch.no_grad():
                self.sec_strain_out.weight.zero_()

    def forward(
        self,
        pooled_s: torch.Tensor,
        cond_graph: torch.Tensor,
        pooled_0e2e: torch.Tensor,
        stress_coeff_6: torch.Tensor,
        stress_invariants_graph: torch.Tensor,
        fmax_pred_graph: torch.Tensor,
        delta_eps_prev: Optional[torch.Tensor] = None,
        stress_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns Sym(3) w_strain: (B, 3, 3) with ||w_strain_b||_F < max_strain."""
        B = pooled_s.shape[0]
        if B == 0:
            return torch.zeros((0, 3, 3), dtype=pooled_s.dtype, device=pooled_s.device)

        p_dtype = self.ctx_mlp[0].weight.dtype
        C = self.strain_channels
        TC = self.total_channels

        p_0e = pooled_0e2e[:, :C].to(p_dtype)
        p_2e = pooled_0e2e[:, C:].view(B, C, 5).to(p_dtype)

        # Scale predicted stress spherical coeffs to GPa (~O(1) magnitude)
        s_coeff_gpa = (stress_coeff_6.to(torch.float32) * EV_PER_A3_TO_GPA).to(p_dtype)
        cat_0e = torch.cat([p_0e, s_coeff_gpa[:, :1]], dim=-1)  # (B, C+1)
        cat_2e = torch.cat([p_2e, s_coeff_gpa[:, 1:].view(B, 1, 5)], dim=1)  # (B, C+1, 5)

        log_fmax = torch.log1p(fmax_pred_graph.to(torch.float32)).unsqueeze(-1).to(p_dtype)
        sc_in = torch.cat(
            [pooled_s.to(p_dtype), cond_graph.to(p_dtype), stress_invariants_graph.to(p_dtype), log_fmax],
            dim=-1,
        )
        ctx = self.ctx_mlp(sc_in)
        g_0e, b_0e, g_2e = ctx[:, :TC], ctx[:, TC : 2 * TC], ctx[:, 2 * TC :]

        mod_0e = cat_0e * (1.0 + g_0e) + b_0e
        mod_2e = (cat_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(B, TC * 5)
        feat_0e2e = torch.cat([mod_0e, mod_2e], dim=-1)  # (B, 6*(C+1))

        raw_coeff_6 = self.lin_strain_out(feat_0e2e)  # (B, 6)

        if self.enable_secant_memory and delta_eps_prev is not None and stress_prev is not None:
            work_sec_dt = torch.float64 if stress_coeff_6.dtype == torch.float64 else torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                b_sym = self.sym_basis.to(work_sec_dt)
                deps1 = 0.5 * (delta_eps_prev.to(work_sec_dt) + delta_eps_prev.to(work_sec_dt).transpose(-1, -2))
                s1_gpa = 0.5 * (stress_prev.to(work_sec_dt) + stress_prev.to(work_sec_dt).transpose(-1, -2)) * EV_PER_A3_TO_GPA
                s2_gpa = torch.einsum("bc,cij->bij", stress_coeff_6.to(work_sec_dt) * EV_PER_A3_TO_GPA, b_sym)
                s2_gpa = 0.5 * (s2_gpa + s2_gpa.transpose(-1, -2))
                ds_21_gpa = s2_gpa - s1_gpa

                # Orthonormal CartesianTensor("ij=ji") projection -> exact 1x0e + 1x2e spherical irreps!
                c_deps1 = torch.einsum("cij,bij->bc", b_sym, deps1 / 0.02).to(p_dtype)
                c_ds21 = torch.einsum("cij,bij->bc", b_sym, ds_21_gpa).to(p_dtype)
                c_s1 = torch.einsum("cij,bij->bc", b_sym, s1_gpa).to(p_dtype)

                dot_s2_s1 = torch.asinh(torch.sum((s2_gpa * s1_gpa).reshape(B, -1), dim=-1))
                curv_s = torch.asinh(torch.sum(((-ds_21_gpa) * deps1).reshape(B, -1), dim=-1) / 0.05)
                deps1_frob = torch.sqrt(torch.sum((deps1 * deps1).reshape(B, -1), dim=-1) + 1e-12)
                ds21_frob = torch.sqrt(torch.sum((ds_21_gpa * ds_21_gpa).reshape(B, -1), dim=-1) + 1e-12)
                sec_s_inv = torch.stack(
                    [
                        dot_s2_s1,
                        curv_s,
                        torch.log1p(deps1_frob / 0.01),
                        torch.log1p(ds21_frob / 0.50),
                    ],
                    dim=-1,
                ).to(p_dtype)

            CS = self.sec_strain_channels
            TSC = self.total_sec_channels
            sec_0e = torch.cat(
                [p_0e[:, :CS], c_deps1[:, :1], c_ds21[:, :1], s_coeff_gpa[:, :1], c_s1[:, :1]],
                dim=-1,
            )  # (B, CS + 4)
            sec_2e = torch.cat(
                [
                    p_2e[:, :CS, :],
                    c_deps1[:, 1:].view(B, 1, 5),
                    c_ds21[:, 1:].view(B, 1, 5),
                    s_coeff_gpa[:, 1:].view(B, 1, 5),
                    c_s1[:, 1:].view(B, 1, 5),
                ],
                dim=1,
            )  # (B, CS + 4, 5)
            sec_ctx = self.sec_ctx_mlp(torch.cat([sc_in, sec_s_inv], dim=-1))
            sg_0e, sb_0e, sg_2e = sec_ctx[:, :TSC], sec_ctx[:, TSC : 2 * TSC], sec_ctx[:, 2 * TSC :]
            smod_0e = sec_0e * (1.0 + sg_0e) + sb_0e
            smod_2e = (sec_2e * (1.0 + sg_2e).unsqueeze(-1)).reshape(B, TSC * 5)
            raw_coeff_6 = raw_coeff_6 + self.sec_strain_out(torch.cat([smod_0e, smod_2e], dim=-1))

        work_dt = torch.float64 if raw_coeff_6.dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            raw_strain = torch.einsum("bc,cij->bij", raw_coeff_6.to(work_dt), self.sym_basis.to(work_dt))
            raw_strain = 0.5 * (raw_strain + raw_strain.transpose(-1, -2))

            frob = torch.sqrt(torch.sum(raw_strain.reshape(B, -1) ** 2, dim=-1) + 1e-12)  # (B,)
            s_max = self.max_strain
            scale_b = ((s_max / frob) * torch.tanh(frob / s_max)).view(B, 1, 1)
            out_strain = raw_strain * scale_b
        return out_strain.to(p_dtype)


class V30MicroRefinerModel(nn.Module):
    """Stage-2 Near-Equilibrium Pure-Student Crystal Micro-Refiner (`0` Teacher FIRE steps)."""

    _SECANT_KEY_SUBSTRINGS: Tuple[str, ...] = (
        "edge_spring_head.sec_",
        "micro_x_head.lin_sec_1o.",
        "micro_x_head.sec_gate_mlp.",
        "micro_x_head.sec_disp_out.",
        "micro_strain_head.sec_ctx_mlp.",
        "micro_strain_head.sec_strain_out.",
    )

    @classmethod
    def is_secant_param_key(cls, key: str) -> bool:
        return any(sub in key for sub in cls._SECANT_KEY_SUBSTRINGS)

    def __init__(
        self,
        n_species: int = 89,
        lmax: int = 4,
        hidden_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        n_layers: int = 6,
        cutoffs: Sequence[float] = (3.0, 7.0),
        radial_basis_size: int = 64,
        radial_mlp_size: int = 64,
        radial_mlp_layers: int = 2,
        radial_polynomial_p: float = 6.0,
        mlp_init_scale: float = 4.0,
        index_weights: bool = False,
        layer_norm: bool = True,
        shift: float = -4.3250839528546265,
        scale: float = 0.8080419656942678,
        avg_n_neighbors: float = 39.200198903821516,
        atom_energies: Optional[Sequence[float]] = None,
        atomic_numbers: Optional[Sequence[int]] = None,
        use_kernel: bool = True,
        model_name: str = "prophet-06",
        cond_dim: int = 256,
        max_disp_A: float = 0.50,
        max_strain: float = 0.10,
        enable_edge_spring: bool = False,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_secant_memory: bool = False,
    ) -> None:
        super().__init__()
        self.n_species = int(n_species)
        self.lmax = int(lmax)
        self.n_layers = int(n_layers)
        self.cutoffs = [float(c) for c in cutoffs]
        self.max_cutoff = float(max(self.cutoffs))
        self.radial_basis_size = int(radial_basis_size)
        self.radial_polynomial_p = float(radial_polynomial_p)
        self.model_name = str(model_name)
        self.cond_dim = int(cond_dim)
        self.use_kernel = resolve_use_kernel(use_kernel)
        self.max_disp_A = float(max_disp_A)
        self.max_strain = float(max_strain)
        self.enable_edge_spring = bool(enable_edge_spring)
        self.edge_spring_cutoff = min(float(edge_spring_cutoff), self.max_cutoff)
        self.edge_spring_hidden_dim = int(edge_spring_hidden_dim)
        self.enable_secant_memory = bool(enable_secant_memory)

        self.sh_irreps = o3.Irreps.spherical_harmonics(self.lmax)
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.scalar_dim = self.hidden_irreps.filter(keep=["0e"]).num_irreps
        input_irreps = o3.Irreps(f"{self.scalar_dim}x0e")

        # 1. Exact Prophet multi-cutoff radial stem
        self.node_z_emb_fn1 = nn.Embedding(self.n_species, self.scalar_dim)
        self.node_z_emb_fn2 = nn.Embedding(self.n_species, self.scalar_dim)
        self.rbf_proj1 = nn.ModuleList(
            [nn.Linear(self.radial_basis_size, self.scalar_dim) for _ in self.cutoffs]
        )
        self.rbf_proj2 = nn.ModuleList(
            [nn.Linear(self.radial_basis_size, self.scalar_dim) for _ in self.cutoffs]
        )
        self.mc_proj = ScalarMLP(
            self.scalar_dim * len(self.cutoffs), self.scalar_dim, self.scalar_dim
        )
        self.update_mlp = ScalarMLP(self.scalar_dim * 2, self.scalar_dim, self.scalar_dim)

        if self.model_name == "prophet-06":
            self.edge_radial_fn = nn.ModuleList(
                [GaussianSmearing(0.0, c, self.radial_basis_size, 2.0) for c in self.cutoffs]
            )

        # 2. Completion embedder + AdaLN-Zero MCSD blocks
        self.completion_embedder = CompletionEmbedder(embed_dim=self.cond_dim)
        self.init_cond_proj = nn.Linear(self.cond_dim, self.scalar_dim)
        nn.init.zeros_(self.init_cond_proj.weight)
        nn.init.zeros_(self.init_cond_proj.bias)

        self.layers = nn.ModuleList(
            [
                ProphetFlowBlock(
                    input_irreps=input_irreps if i == 0 else self.hidden_irreps,
                    hidden_irreps=self.hidden_irreps,
                    output_irreps=self.hidden_irreps,
                    sh_irreps=self.sh_irreps,
                    n_species=self.n_species,
                    radial_basis_size=self.radial_basis_size,
                    radial_mlp_size=radial_mlp_size,
                    radial_mlp_layers=radial_mlp_layers,
                    mlp_init_scale=mlp_init_scale,
                    avg_n_neighbors=avg_n_neighbors,
                    index_weights=index_weights,
                    layer_norm=layer_norm,
                    kernel=self.use_kernel,
                    cutoffs=self.cutoffs,
                    cond_dim=self.cond_dim,
                )
                for i in range(self.n_layers)
            ]
        )

        # 3. Equivariant internal Force & Stress distillation heads + Force/Stress-conditioned Trust-Region heads
        vec_ch = self.hidden_irreps.count("1o") if self.hidden_irreps.count("1o") > 0 else 96
        str_ch = self.hidden_irreps.count("2e") if self.hidden_irreps.count("2e") > 0 else 64

        self.force_distill_head = EquivariantForceDistillHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            vec_channels=vec_ch,
        )
        self.stress_distill_head = EquivariantStressDistillHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            strain_channels=str_ch,
        )
        self.edge_spring_head: Optional[PairwiseEdgeSpringHead] = None
        if self.enable_edge_spring:
            self.edge_spring_head = PairwiseEdgeSpringHead(
                scalar_dim=self.scalar_dim,
                cond_dim=self.cond_dim,
                hidden_dim=self.edge_spring_hidden_dim,
                cutoff=self.edge_spring_cutoff,
                polynomial_p=self.radial_polynomial_p,
                enable_secant_memory=self.enable_secant_memory,
            )

        self.micro_x_head = ForceConditionedTrustRegionXHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            vec_channels=vec_ch,
            max_disp_A=self.max_disp_A,
            enable_secant_memory=self.enable_secant_memory,
            sec_vec_channels=min(32, vec_ch),
        )
        self.micro_strain_head = StressConditionedTrustRegionStrainHead(
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            strain_channels=str_ch,
            max_strain=self.max_strain,
            enable_secant_memory=self.enable_secant_memory,
            sec_strain_channels=min(16, str_ch),
        )
        self.aux_energy_head = AuxEnergyHead(
            scalar_dim=self.scalar_dim,
            n_species=self.n_species,
            shift=shift,
            scale=scale,
            atom_energies=atom_energies,
        )

        z_lut = torch.full((128,), -1, dtype=torch.long)
        sp_cov = torch.full((self.n_species,), 1.20, dtype=torch.float32)
        cov_np = np.asarray(_ASE_COVALENT_RADII, dtype=np.float32)
        if atomic_numbers is not None:
            for idx, z in enumerate(sorted(atomic_numbers)):
                z_int = int(z)
                if 0 <= z_int < 128:
                    z_lut[z_int] = idx
                if idx < self.n_species and 0 <= z_int < len(cov_np):
                    r_c = float(cov_np[z_int])
                    sp_cov[idx] = r_c if r_c > 0.15 else 0.70
        self.register_buffer("z_to_species_lut", z_lut, persistent=True)
        self.register_buffer("species_cov_radii", sp_cov, persistent=False)

    def map_atomic_numbers(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """Map raw atomic numbers Z in [1..94] to Prophet species indices [0..88]."""
        sp = self.z_to_species_lut[atomic_numbers.long()]
        if (sp < 0).any():
            bad = torch.unique(atomic_numbers[sp < 0]).tolist()
            raise ValueError(f"Unsupported atomic numbers for Prophet backbone: {bad}")
        return sp

    def load_state_dict_compat(
        self,
        state_dict: Dict[str, torch.Tensor],
        use_kernel: Optional[bool] = None,
    ) -> Tuple[List[str], List[str]]:
        """Loads checkpoint state_dict seamlessly across GPU (`use_kernel=True`), CPU (`e3nn`),
        Cycle-02 -> Cycle-03 (`enable_edge_spring=True`), and Cycle-03 -> V3.2 (`enable_secant_memory=True`) warm-starts."""
        eff_kernel = self.use_kernel if use_kernel is None else bool(use_kernel)
        filtered = {k: v for k, v in state_dict.items() if ".tp." not in k and k != "species_cov_radii"}
        has_src_edge_spring = any(k.startswith("edge_spring_head.") for k in filtered)
        allow_missing_edge_spring = self.enable_edge_spring and (not has_src_edge_spring)
        has_src_secant = any(self.is_secant_param_key(k) for k in filtered)
        allow_missing_secant = self.enable_secant_memory and (not has_src_secant)

        if eff_kernel and not allow_missing_edge_spring and not allow_missing_secant:
            res = self.load_state_dict(filtered, strict=True)
            return list(res.missing_keys), list(res.unexpected_keys)

        missing, unexpected = self.load_state_dict(filtered, strict=False)
        bad_missing = [
            k
            for k in missing
            if ".tp." not in k
            and k != "species_cov_radii"
            and not (allow_missing_edge_spring and k.startswith("edge_spring_head."))
            and not (allow_missing_secant and self.is_secant_param_key(k))
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"State dict mismatch in V30MicroRefinerModel: missing={bad_missing}, unexpected={unexpected}"
            )
        with torch.no_grad():
            if allow_missing_edge_spring and self.edge_spring_head is not None:
                self.edge_spring_head.out_proj.weight.zero_()
                self.edge_spring_head.out_proj.bias.zero_()
            if allow_missing_secant and self.enable_secant_memory:
                self.micro_x_head.sec_disp_out.weight.zero_()
                self.micro_strain_head.sec_strain_out.weight.zero_()
                if self.edge_spring_head is not None and hasattr(self.edge_spring_head, "sec_out_proj"):
                    self.edge_spring_head.sec_out_proj.weight.zero_()
                    self.edge_spring_head.sec_out_proj.bias.zero_()
        return list(missing), list(unexpected)

    def load_pretrained_prophet_weights(self, ckpt_path: Union[str, Path]) -> Dict[str, Any]:
        """Depth-strided warm-start from `prophet-oame-mbd.pt` (compatible with both GPU kernel & CPU e3nn)."""
        ckpt_path = Path(ckpt_path)
        with open(ckpt_path, "rb") as f:
            cfg = json.loads(f.readline().decode())
            raw_sd = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)

        raw_sd = {k: v for k, v in raw_sd.items() if ".tp." not in k}
        new_sd: Dict[str, torch.Tensor] = {}

        stem_prefixes = ("node_z_emb_fn1", "node_z_emb_fn2", "rbf_proj1", "rbf_proj2", "mc_proj", "update_mlp", "edge_radial_fn")
        for k, v in raw_sd.items():
            if k.startswith(stem_prefixes):
                new_sd[k] = v
            elif k.startswith("readout."):
                new_sd[f"aux_energy_head.{k}"] = v

        if "atom_energies" in cfg and "atomic_numbers" in cfg:
            ae = [float(cfg["atom_energies"][str(z)]) for z in cfg["atomic_numbers"]]
            new_sd["aux_energy_head.atom_energies"] = torch.tensor(ae, dtype=torch.float32)
        self.aux_energy_head.shift = float(cfg.get("shift", self.aux_energy_head.shift))
        self.aux_energy_head.scale = float(cfg.get("scale", self.aux_energy_head.scale))

        n_teacher_full = int(cfg.get("n_layers", 10)) - 1
        src_indices = ProphetFlowModel.select_teacher_layer_indices(self.n_layers, n_teacher_full)
        matched_block_tensors = 0
        for dst_idx, src_idx in enumerate(src_indices):
            src_prefix = f"layers.{src_idx}."
            dst_prefix = f"layers.{dst_idx}."
            for k, v in raw_sd.items():
                if k.startswith(src_prefix):
                    target_key = dst_prefix + k[len(src_prefix) :]
                    if target_key in self.state_dict() and self.state_dict()[target_key].shape == v.shape:
                        new_sd[target_key] = v
                        matched_block_tensors += 1

        for extra_idx in range(len(src_indices), self.n_layers):
            with torch.no_grad():
                self.layers[extra_idx].mix_irreps.weight.mul_(0.02)
                self.layers[extra_idx].mix_scalars.weight.mul_(0.02)
                if self.layers[extra_idx].mix_scalars.bias is not None:
                    self.layers[extra_idx].mix_scalars.bias.zero_()

        missing, unexpected = self.load_state_dict(new_sd, strict=False)
        unmapped_core = [
            k
            for k in missing
            if k.startswith(stem_prefixes)
            or (
                k.startswith("layers.")
                and int(k.split(".")[1]) < len(src_indices)
                and "ada_proj" not in k
                and ".tp." not in k
            )
        ]
        if unmapped_core:
            raise RuntimeError(f"Unexpected missing core Prophet weights during V3.0 warm-start: {unmapped_core}")

        return {
            "teacher_layers_mapped": src_indices,
            "loaded_tensors": len(new_sd),
            "matched_block_tensors": matched_block_tensors,
            "unexpected_keys": unexpected,
        }

    @classmethod
    def from_pretrained_prophet(
        cls,
        ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        n_layers: int = 6,
        cond_dim: int = 256,
        max_disp_A: float = 0.50,
        max_strain: float = 0.10,
        enable_edge_spring: bool = False,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_secant_memory: bool = False,
        use_kernel: Optional[bool] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "V30MicroRefinerModel":
        """Construct V3.0/V3.2 Micro-Refiner and warm-start backbone from `prophet-oame-mbd.pt`."""
        with open(ckpt_path, "rb") as f:
            cfg = json.loads(f.readline().decode())
        atomic_nums = [int(z) for z in cfg["atomic_numbers"]]
        atom_energies = [float(cfg["atom_energies"][str(z)]) for z in atomic_nums]

        if device is not None and torch.device(device).type != "cuda":
            eff_kernel = False
        elif not torch.cuda.is_available():
            eff_kernel = False
        elif use_kernel is None:
            eff_kernel = True
        else:
            eff_kernel = bool(use_kernel)

        model = cls(
            n_species=len(atomic_nums),
            lmax=int(cfg["lmax"]),
            hidden_irreps=cfg["hidden_irreps"],
            n_layers=n_layers,
            cutoffs=cfg["cutoffs"],
            radial_basis_size=int(cfg["radial_basis_size"]),
            radial_mlp_size=int(cfg["radial_mlp_size"]),
            radial_mlp_layers=int(cfg["radial_mlp_layers"]),
            radial_polynomial_p=float(cfg["radial_polynomial_p"]),
            mlp_init_scale=float(cfg["mlp_init_scale"]),
            index_weights=bool(cfg["index_weights"]),
            layer_norm=bool(cfg["layer_norm"]),
            shift=float(cfg["shift"]),
            scale=float(cfg["scale"]),
            avg_n_neighbors=float(cfg["avg_n_neighbors"]),
            atom_energies=atom_energies,
            atomic_numbers=atomic_nums,
            use_kernel=eff_kernel,
            model_name=cfg.get("model_name", "prophet-06"),
            cond_dim=cond_dim,
            max_disp_A=max_disp_A,
            max_strain=max_strain,
            enable_edge_spring=enable_edge_spring,
            edge_spring_cutoff=edge_spring_cutoff,
            edge_spring_hidden_dim=edge_spring_hidden_dim,
            enable_secant_memory=enable_secant_memory,
        )
        model.load_pretrained_prophet_weights(ckpt_path)
        if device is not None:
            model = model.to(device)
        return model

    def forward(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Union[float, torch.Tensor] = 1.0,
        return_hidden: bool = False,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Single pure-student micro-refinement forward pass (0 autograd calls)."""
        N = species.shape[0]
        B = cell.shape[0]
        in_dtype = frac_coords.dtype
        p_dtype = self.node_z_emb_fn1.weight.dtype

        if not torch.is_tensor(lam):
            lam_tensor = torch.full((B,), float(lam), dtype=p_dtype, device=cell.device)
        else:
            lam_tensor = lam.to(device=cell.device, dtype=p_dtype).view(B)

        with torch.amp.autocast("cuda", enabled=False):
            if edge_index is None or edge_shifts is None:
                edge_index, edge_shifts, displacements = build_pbc_radius_graph(
                    frac_coords=frac_coords,
                    cell=cell,
                    batch=batch,
                    cutoff=self.max_cutoff,
                    num_graphs=B,
                )
            else:
                work_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
                df_diff = (
                    frac_coords.to(work_dt).index_select(0, edge_index[0])
                    - frac_coords.to(work_dt).index_select(0, edge_index[1])
                    + edge_shifts.to(work_dt)
                )
                edge_cells = cell.to(work_dt).index_select(0, batch.index_select(0, edge_index[1]))
                displacements = torch.bmm(df_diff.unsqueeze(-2), edge_cells).squeeze(-2).to(in_dtype)

            senders, receivers = edge_index[0], edge_index[1]
            disp_p = displacements.to(p_dtype)
            edge_distance = torch.linalg.norm(disp_p, ord=2, dim=-1)
            medge_masks = [edge_distance < c for c in self.cutoffs]

        node_z1 = self.node_z_emb_fn1(species)
        node_z2 = self.node_z_emb_fn2(species)

        multi_scalars = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_distance[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj1[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            msg = node_z1[s_m] * edge_radial * edge_env
            msg_aggr = scatter(msg, r_m, dim=0, dim_size=N).to(node_z1.dtype)
            multi_scalars.append(msg_aggr)

        node_scalars = self.mc_proj(torch.cat(multi_scalars, dim=-1))
        node_scalars = self.update_mlp(torch.cat([node_z2, node_scalars], dim=-1))

        cond_graph = self.completion_embedder(lam_tensor)  # (B, cond_dim)
        cond_node = cond_graph.index_select(0, batch)  # (N, cond_dim)
        node_scalars = node_scalars + self.init_cond_proj(cond_node)

        multi_edge_scalars = []
        medge_envelopes = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_distance[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj2[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            es = (node_scalars[s_m] + node_scalars[r_m]) * edge_radial * edge_env
            multi_edge_scalars.append(es)
            medge_envelopes.append(edge_env)

        with torch.amp.autocast("cuda", enabled=False):
            sh = o3.spherical_harmonics(
                self.sh_irreps,
                disp_p,
                normalize=True,
                normalization="component",
            )

        hidden_dict: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        node_irreps: Optional[torch.Tensor] = None
        for l_idx, block in enumerate(self.layers):
            node_scalars, node_irreps = block(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                species=species,
                sh=sh,
                multi_edge_scalars=multi_edge_scalars,
                senders=senders,
                receivers=receivers,
                medge_masks=medge_masks,
                medge_envelopes=medge_envelopes,
            )
            if return_hidden:
                hidden_dict[l_idx] = (node_scalars, node_irreps)

        assert node_irreps is not None

        # 1. Internal Equivariant Force & Stress Predictions + Trust-Region Heads (shielded from outer bf16 autocast!)
        step_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            pred_forces, force_gated_1o, s_ffn = self.force_distill_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )
            pred_stress, stress_coeff_6, pooled_0e2e, pooled_s = self.stress_distill_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )

            delta_u_prev = secant_state.get("delta_u_prev", None) if secant_state is not None else None
            forces_prev = secant_state.get("forces_prev", None) if secant_state is not None else None
            delta_eps_prev = secant_state.get("delta_eps_prev", None) if secant_state is not None else None
            stress_prev = secant_state.get("stress_prev", None) if secant_state is not None else None

            prev_displacements: Optional[torch.Tensor] = None
            if (
                self.enable_secant_memory
                and secant_state is not None
                and secant_state.get("delta_f_prev", None) is not None
                and secant_state.get("cell_prev", None) is not None
            ):
                if senders.numel() > 0:
                    # Sheet-continuous Step-1 fractional coordinates in Step-2's current lattice frame:
                    # cancels ANY periodic wrap offset `k` identically (`(f_m0 + df_1 - k) - df_1 + (S_w) == f_m0 - k + S_w`)!
                    f_prev_aligned = frac_coords.detach().to(step_dt) - secant_state["delta_f_prev"].to(step_dt)
                    df_prev_e = (
                        f_prev_aligned.index_select(0, senders)
                        - f_prev_aligned.index_select(0, receivers)
                        + edge_shifts.detach().to(step_dt)
                    )
                    edge_cells_prev = secant_state["cell_prev"].to(step_dt).index_select(
                        0, batch.index_select(0, receivers)
                    )
                    prev_displacements = torch.bmm(df_prev_e.unsqueeze(-2), edge_cells_prev).squeeze(-2)
                else:
                    prev_displacements = torch.zeros((0, 3), dtype=step_dt, device=cell.device)

            delta_u_edge: Optional[torch.Tensor] = None
            if self.edge_spring_head is not None:
                # Reconstruct full-graph edge_scalars aligned with `senders`/`receivers` from largest cutoff (`max_cutoff`)
                max_idx = int(np.argmax(self.cutoffs))
                m_max = medge_masks[max_idx]
                if bool(m_max.all()):
                    es_full = multi_edge_scalars[max_idx]
                else:
                    es_full = torch.zeros(
                        (senders.numel(), self.scalar_dim),
                        dtype=multi_edge_scalars[max_idx].dtype,
                        device=senders.device,
                    )
                    es_full[m_max] = multi_edge_scalars[max_idx]
                atom_cov = self.species_cov_radii.index_select(0, species.long())
                delta_u_edge = self.edge_spring_head(
                    s_ffn=s_ffn,
                    cond_node=cond_node,
                    pred_forces=pred_forces,
                    senders=senders,
                    receivers=receivers,
                    displacements=displacements,
                    edge_scalars_full=es_full,
                    atom_cov_radii=atom_cov,
                    num_nodes=N,
                    prev_displacements=prev_displacements,
                    delta_u_prev=delta_u_prev,
                    forces_prev=forces_prev,
                )

            # O(3)-invariant force/stress magnitudes for learned Quasi-Newton preconditioning
            stress_gpa = pred_stress.to(torch.float32) * EV_PER_A3_TO_GPA
            frob_s_gpa = torch.sqrt(torch.sum(stress_gpa.reshape(B, -1) ** 2, dim=-1) + 1e-12)
            tr_s_gpa = torch.diagonal(stress_gpa, dim1=-2, dim2=-1).sum(dim=-1) / 3.0
            stress_invariants_graph = torch.stack([torch.log1p(frob_s_gpa), tr_s_gpa], dim=-1)  # (B, 2)

            f_atom_mag = torch.sqrt(torch.sum(pred_forces.to(torch.float32) ** 2, dim=-1) + 1e-12)
            fmax_pred_graph = torch.zeros((B,), dtype=torch.float32, device=cell.device)
            if N > 0 and B > 0:
                fmax_pred_graph.scatter_reduce_(0, batch, f_atom_mag, reduce="amax", include_self=True)

            # 2. Trust-Region Bounded Force/Stress-Conditioned Micro-Displacement & Micro-Strain Heads
            w_cart = self.micro_x_head(
                s_ffn=s_ffn,
                node_irreps=node_irreps,
                cond_node=cond_node,
                pred_forces=pred_forces,
                force_gated_1o=force_gated_1o,
                stress_invariants_graph=stress_invariants_graph,
                batch=batch,
                num_graphs=B,
                delta_u_edge=delta_u_edge,
                delta_u_prev=delta_u_prev,
                forces_prev=forces_prev,
            ).to(step_dt)

            w_strain = self.micro_strain_head(
                pooled_s=pooled_s,
                cond_graph=cond_graph,
                pooled_0e2e=pooled_0e2e,
                stress_coeff_6=stress_coeff_6,
                stress_invariants_graph=stress_invariants_graph,
                fmax_pred_graph=fmax_pred_graph,
                delta_eps_prev=delta_eps_prev,
                stress_prev=stress_prev,
            ).to(step_dt)

            aux_e = self.aux_energy_head(
                node_scalars=node_scalars,
                species=species,
                batch=batch,
                num_graphs=B,
            ).to(step_dt)

            frac_in_step = frac_coords.to(step_dt)
            cell_in_step = cell.to(step_dt)
            lam_step = lam_tensor.to(step_dt)
            frac_next_unwrap = step_fractional_coords(
                frac_coords=frac_in_step,
                w_cart=w_cart,
                cell=cell_in_step,
                lam=lam_step,
                batch=batch,
                num_graphs=B,
                wrap=False,
            )
            frac_next = mod_unit_interval(frac_next_unwrap).to(in_dtype)
            cell_next = exp_strain_step(
                cell=cell_in_step,
                w_strain=w_strain,
                lam=lam_step,
            ).to(in_dtype)

            lam_atom = lam_step.index_select(0, batch).unsqueeze(-1) if N > 0 else torch.zeros((0, 1), dtype=step_dt, device=cell.device)
            w_cart_zero = project_zero_com(w_cart, batch=batch, num_graphs=B)
            next_secant_state: Dict[str, torch.Tensor] = {
                "delta_f_prev": (frac_next_unwrap - frac_in_step).detach(),
                "cell_prev": cell_in_step.detach(),
                "delta_u_prev": (lam_atom * w_cart_zero).detach(),
                "forces_prev": pred_forces.detach().to(step_dt),
                "delta_eps_prev": (lam_step.view(B, 1, 1) * w_strain).detach(),
                "stress_prev": pred_stress.detach().to(step_dt),
            }

            frac_next_unwrap = frac_next_unwrap.to(in_dtype)
            w_cart = w_cart.to(in_dtype)
            w_strain = w_strain.to(in_dtype)
            aux_e = aux_e.to(in_dtype)

        out: Dict[str, Any] = {
            "w_cart": w_cart,
            "w_strain": w_strain,
            "frac_next": frac_next,
            "frac_next_unwrap": frac_next_unwrap,
            "cell_next": cell_next,
            "pred_forces": pred_forces.to(in_dtype),
            "pred_stress": pred_stress.to(in_dtype),
            "aux_energy_per_atom": aux_e,
            "secant_state": next_secant_state,
        }
        if return_hidden:
            out["hidden"] = hidden_dict
        return out

    @torch.no_grad()
    def rollout_micro_steps(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        num_steps: int = 2,
    ) -> Dict[str, Any]:
        """Pure-student multi-step micro-refinement (`lam_k = 1 / (K - k)`, 0 Teacher calls!)."""
        B = cell.shape[0]
        cur_f = frac_coords
        cur_c = cell
        sec_state: Optional[Dict[str, torch.Tensor]] = None
        last_out: Optional[Dict[str, Any]] = None
        K = max(1, int(num_steps))
        for k in range(K):
            lam_k = torch.full((B,), 1.0 / float(K - k), dtype=torch.float32, device=cell.device)
            last_out = self.forward(
                species=species,
                frac_coords=cur_f,
                cell=cur_c,
                batch=batch,
                lam=lam_k,
                return_hidden=False,
                secant_state=sec_state,
            )
            cur_f = last_out["frac_next"]
            cur_c = last_out["cell_next"]
            sec_state = last_out.get("secant_state", None)
        assert last_out is not None
        return last_out
