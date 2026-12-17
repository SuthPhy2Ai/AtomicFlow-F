"""MCSD-Flow Student Backbone & Unified 1-Step / Shortcut Crystal Flow Model.

Adapts Kairos Prophet (Multi-Cutoff Steerable Descriptor, lmax=4, cutoffs=[3.0, 7.0] A,
hidden_irreps="256x0e + 96x1o + 64x2e + 32x3o + 32x4e") into an autograd-free
direct crystal flow network conditioned on autonomous completion ratio lam = d / (1 - t):
  - 100% lossless depth-strided warm-start from prophet-oame-mbd.pt (layers [0,2,4,6,7,8] for 6L)
  - Equivariant AdaLN-Zero conditioning (pure 0e channel-wise scaling on l>=1, zero bias)
  - GPU-native vectorized PBC radius graph builder (exact under O(3), T^3, and supercells)
  - Direct 1o velocity head, 0e+2e symmetric log-strain head, and auxiliary 0e energy head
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

from prophet.layer_norm import RMSLayerNorm
from prophet.model import (
    EQFFN,
    GaussianSmearing,
    ScalarMLP,
    TPConvolution,
    bessel_basis,
    polynomial_cutoff,
    scatter,
)

from prophet_flow.manifold.crystal_quotient import (
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step
from prophet_flow.models.completion_embedder import CompletionEmbedder
from prophet_flow.models.direct_heads import (
    AuxEnergyHead,
    DirectStrainVelocityHead,
    DirectVelocityXHead,
)

import os

DEFAULT_PROPHET_CKPT = os.environ.get("PROPHET_CKPT_PATH", "checkpoints/prophet-oame-mbd.pt")


def build_pbc_radius_graph(
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float = 7.0,
    num_graphs: Optional[int] = None,
    max_S: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU periodic-boundary radius graph builder exact for arbitrary skewed/small cells.

    Matches matscipy.neighbours.neighbour_list("ijS", cutoff=cutoff) + Prophet edge
    convention edge_index = stack([senders, receivers]) with:
        r = (frac[senders] - frac[receivers] + edge_shifts) @ cell[batch[receivers]],
    including periodic self-images (i == j, S != 0) so 1x1x1 primitive cells and
    2x2x2 supercells produce 100% identical local environments.

    Returns:
        edge_index: LongTensor (2, E) where edge_index[0] = senders, edge_index[1] = receivers.
        edge_shifts: FloatTensor (E, 3) integer lattice shift vectors relative to frac_coords.
        displacements: FloatTensor (E, 3) differentiable Cartesian vectors r_j + S @ L - r_i.
    """
    device = frac_coords.device
    orig_dtype = frac_coords.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    N = frac_coords.shape[0]
    B = int(num_graphs) if num_graphs is not None else (int(batch.max().item()) + 1 if N > 0 else 0)

    if N == 0 or B == 0:
        empty_idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        empty_vec = torch.zeros((0, 3), dtype=orig_dtype, device=device)
        return empty_idx, empty_vec, empty_vec

    with torch.no_grad():
        f64 = frac_coords.detach().to(torch.float64)
        k_wrap = torch.floor(f64)
        f_wrap = f64 - k_wrap  # strictly in [0, 1)
        # Guard numerical edge 1.0
        f_wrap = torch.where(f_wrap >= 1.0, f_wrap - 1.0, f_wrap)

        cell64 = cell.detach().to(torch.float64)
        inv_cell64 = torch.linalg.inv(cell64)
        # Reciprocal column norms bound required integer shifts: |df + S|_alpha <= cutoff * ||(L^-1)_{:,alpha}||_2
        col_norms = torch.linalg.norm(inv_cell64, dim=-2)  # (B, 3)
        n_rep_b = torch.ceil(cutoff * col_norms + 1e-6).long().clamp(min=1, max=max_S)
        nx, ny, nz = n_rep_b.max(dim=0).values.tolist()

        sx = torch.arange(-nx, nx + 1, dtype=torch.float64, device=device)
        sy = torch.arange(-ny, ny + 1, dtype=torch.float64, device=device)
        sz = torch.arange(-nz, nz + 1, dtype=torch.float64, device=device)
        gx, gy, gz = torch.meshgrid(sx, sy, sz, indexing="ij")
        shifts_grid = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)  # (M, 3)
        is_zero_shift = (shifts_grid == 0.0).all(dim=-1)  # (M,)
        M = shifts_grid.shape[0]

        # Sort nodes by batch index (fast no-op if already contiguous)
        perm = torch.argsort(batch, stable=True)
        batch_sorted = batch.index_select(0, perm)
        counts = torch.bincount(batch_sorted, minlength=B)
        N_max = int(counts.max().item())
        offsets = torch.cumsum(counts, dim=0) - counts

        local_idx = torch.arange(N, device=device) - offsets.index_select(0, batch_sorted)
        f_pad = torch.zeros((B, N_max, 3), dtype=torch.float64, device=device)
        node_id_pad = torch.full((B, N_max), -1, dtype=torch.long, device=device)
        valid_pad = torch.zeros((B, N_max), dtype=torch.bool, device=device)

        f_pad[batch_sorted, local_idx] = f_wrap.index_select(0, perm)
        node_id_pad[batch_sorted, local_idx] = perm
        valid_pad[batch_sorted, local_idx] = True

        # Chunk over graphs so peak temporary tensor stays < ~150 MB even for large supercells
        elems_per_graph = max(1, N_max * N_max * M)
        chunk_B = max(1, 6_000_000 // elems_per_graph)
        r_cut2 = float(cutoff) * float(cutoff)
        eye_n = torch.eye(N_max, dtype=torch.bool, device=device)
        self_zero_mask = eye_n.unsqueeze(-1) & is_zero_shift.view(1, 1, M)  # (N_max, N_max, M)

        senders_list: List[torch.Tensor] = []
        receivers_list: List[torch.Tensor] = []
        shifts_list: List[torch.Tensor] = []

        for b0 in range(0, B, chunk_B):
            b1 = min(B, b0 + chunk_B)
            fp = f_pad[b0:b1]  # (Bc, N_max, 3)
            vp = valid_pad[b0:b1]  # (Bc, N_max)
            nid = node_id_pad[b0:b1]  # (Bc, N_max)
            cc = cell64[b0:b1]  # (Bc, 3, 3)

            # receiver i at dim 1, sender j at dim 2: df = f_j - f_i + S
            df = fp[:, None, :, None, :] - fp[:, :, None, None, :] + shifts_grid[None, None, None, :, :]
            r_cart = torch.einsum("bijmd,bdk->bijmk", df, cc)
            dist2 = (r_cart * r_cart).sum(dim=-1)

            pair_valid = vp[:, :, None, None] & vp[:, None, :, None] & (~self_zero_mask.unsqueeze(0))
            mask = pair_valid & (dist2 < r_cut2) & (dist2 > 1e-16)
            gb, gi, gj, gm = torch.where(mask)
            if gb.numel() > 0:
                recv_g = nid[gb, gi]
                send_g = nid[gb, gj]
                # Convert shift from wrapped frame back to original frac_coords frame:
                # f_wrap[j] - f_wrap[i] + S == frac[j] - frac[i] + (S + k_wrap[i] - k_wrap[j])
                s_eff = shifts_grid[gm] + k_wrap[recv_g] - k_wrap[send_g]
                senders_list.append(send_g)
                receivers_list.append(recv_g)
                shifts_list.append(s_eff)

    if len(senders_list) == 0:
        empty_idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        empty_vec = torch.zeros((0, 3), dtype=orig_dtype, device=device)
        return empty_idx, empty_vec, empty_vec

    senders = torch.cat(senders_list, dim=0)
    receivers = torch.cat(receivers_list, dim=0)
    edge_shifts = torch.cat(shifts_list, dim=0).to(work_dtype)
    edge_index = torch.stack([senders, receivers], dim=0)

    # Differentiable displacement r = (frac[senders] - frac[receivers] + edge_shifts) @ cell[batch[receivers]]
    df_diff = frac_coords.to(work_dtype)[senders] - frac_coords.to(work_dtype)[receivers] + edge_shifts
    edge_cells = cell.to(work_dtype).index_select(0, batch.index_select(0, receivers))
    displacements = torch.bmm(df_diff.unsqueeze(-2), edge_cells).squeeze(-2).to(orig_dtype)
    return edge_index, edge_shifts.to(orig_dtype), displacements


class ProphetFlowBlock(nn.Module):
    """Equivariant MCSD block with AdaLN-Zero completion conditioning.

    Submodule names (tpconv, norm, eq_ffn, mix_irreps, mix_scalars) match
    prophet.model.ProphetBlock identically so pretrained weights load bit-for-bit.
    At initialization, ada_proj is zeroed so the block acts identically to ProphetBlock.
    """

    def __init__(
        self,
        input_irreps: o3.Irreps,
        hidden_irreps: o3.Irreps,
        output_irreps: o3.Irreps,
        sh_irreps: o3.Irreps,
        n_species: int,
        radial_basis_size: int,
        radial_mlp_size: int,
        radial_mlp_layers: int,
        mlp_init_scale: float,
        avg_n_neighbors: float,
        index_weights: bool = False,
        layer_norm: bool = True,
        kernel: bool = True,
        cutoffs: Sequence[float] = (3.0, 7.0),
        cond_dim: int = 256,
    ) -> None:
        super().__init__()
        self.cutoffs = list(cutoffs)
        self.input_irreps = o3.Irreps(input_irreps)
        self.output_irreps = o3.Irreps(output_irreps)
        scalar_dim = self.output_irreps.filter(keep=["0e"]).num_irreps
        self.scalar_dim = scalar_dim
        self.is_first_block = (self.input_irreps == o3.Irreps(f"{scalar_dim}x0e"))

        self.tpconv = nn.ModuleList(
            [
                TPConvolution(
                    input_irreps=self.input_irreps,
                    output_irreps=self.output_irreps,
                    sh_irreps=sh_irreps,
                    n_species=n_species,
                    radial_basis_size=radial_basis_size,
                    radial_mlp_size=radial_mlp_size,
                    radial_mlp_layers=radial_mlp_layers,
                    mlp_init_scale=mlp_init_scale,
                    avg_n_neighbors=avg_n_neighbors,
                    index_weights=index_weights,
                    layer_norm=layer_norm,
                    kernel=kernel,
                    scalar_dim=scalar_dim,
                )
                for _ in self.cutoffs
            ]
        )
        self.norm = nn.ModuleList(
            [
                RMSLayerNorm(
                    irreps=self.output_irreps,
                    centering=False,
                    std_balance_degrees=True,
                )
                for _ in self.cutoffs
            ]
        )
        self.eq_ffn = nn.ModuleList([EQFFN(self.output_irreps) for _ in self.cutoffs])
        self.mix_irreps = o3.Linear(self.output_irreps * len(self.cutoffs), self.output_irreps)
        self.mix_scalars = nn.Linear(scalar_dim * len(self.cutoffs), scalar_dim)

        # Build channel expansion index for O(3)-safe 0e scalar channel gating (no bias on l>=1!)
        out_ch_indices: List[int] = []
        ch_counter = 0
        for mul, ir in self.output_irreps:
            for _ in range(mul):
                out_ch_indices.extend([ch_counter] * ir.dim)
                ch_counter += 1
        self.num_out_channels = ch_counter
        self.register_buffer(
            "out_ch_expand", torch.tensor(out_ch_indices, dtype=torch.long), persistent=False
        )

        # AdaLN-Zero parameters:
        #   gamma_s_in (S), beta_s_in (S), alpha_s_out (S), alpha_irr_out (C_out),
        #   plus gamma_irr_in (C_out) when input_irreps == output_irreps.
        ada_dim = 3 * scalar_dim + (1 if self.is_first_block else 2) * self.num_out_channels
        self.ada_proj = nn.Linear(cond_dim, ada_dim)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def _scale_irreps(self, x_irr: torch.Tensor, ch_gates: torch.Tensor) -> torch.Tensor:
        return x_irr * ch_gates.index_select(-1, self.out_ch_expand)

    def forward(
        self,
        node_scalars: torch.Tensor,
        node_irreps: Optional[torch.Tensor],
        cond_node: torch.Tensor,
        species: torch.Tensor,
        sh: torch.Tensor,
        multi_edge_scalars: List[torch.Tensor],
        senders: torch.Tensor,
        receivers: torch.Tensor,
        medge_masks: List[torch.Tensor],
        medge_envelopes: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ada = self.ada_proj(cond_node)
        S = self.scalar_dim
        C = self.num_out_channels

        gamma_s = ada[:, :S]
        beta_s = ada[:, S : 2 * S]
        alpha_s = ada[:, 2 * S : 3 * S]
        s_mod = node_scalars * (1.0 + gamma_s) + beta_s

        if node_irreps is None or self.is_first_block:
            alpha_irr = ada[:, 3 * S : 3 * S + C]
            irr_in = s_mod
        else:
            gamma_irr = ada[:, 3 * S : 3 * S + C]
            alpha_irr = ada[:, 3 * S + C : 3 * S + 2 * C]
            irr_in = self._scale_irreps(node_irreps, 1.0 + gamma_irr)

        multi_node_irreps = []
        for i, _ in enumerate(self.cutoffs):
            edge_mask = medge_masks[i]
            new_irr = self.tpconv[i](
                irr_in,
                species,
                sh[edge_mask],
                multi_edge_scalars[i],
                senders[edge_mask],
                receivers[edge_mask],
                medge_envelopes[i],
            )
            multi_node_irreps.append(self.norm[i](new_irr))

        multi_irreps = []
        multi_scalars = []
        for i, _ in enumerate(self.cutoffs):
            mscalars = multi_node_irreps[i].narrow(-1, 0, S)
            ns, ni = self.eq_ffn[i](mscalars, multi_node_irreps[i])
            multi_scalars.append(ns)
            multi_irreps.append(ni)

        delta_irr = self.mix_irreps(torch.cat(multi_irreps, dim=-1))
        delta_irr = self._scale_irreps(delta_irr, 1.0 + alpha_irr)
        if node_irreps is not None and node_irreps.shape == delta_irr.shape:
            out_irreps = node_irreps + delta_irr
        else:
            out_irreps = delta_irr

        delta_s = self.mix_scalars(torch.cat(multi_scalars, dim=-1))
        out_scalars = node_scalars + (1.0 + alpha_s) * delta_s
        return out_scalars, out_irreps


class MacroPairwiseEdgeSpringHead(nn.Module):
    """Zero-init reversal-even pairwise bond-spring velocity head (`< 70K` params, `0` extra steps).

    Uses strictly reversal-even PBC multigraph invariants of each directed edge `e = (s -> r, +S)`
    (`r_e = (f_s - f_r + S) @ L`, `r_hat_e = r_e / d_e`):
      1. Symmetric node scalars `h_node[s] + h_node[r]` + symmetric stem edge scalars `es_e`,
      2. Pairwise relative velocity projection `v_par_e = <v_s - v_r, r_hat_e>` (product of two
         reversal-odd polar `1o` vectors -> reversal-even and O(3)-invariant under `det Q = +/-1`),
      3. `|v_par_e|`, `asinh(v_par_e)`, `log1p(||v_s||) + log1p(||v_r||)`, `d_e / cutoff`, and
         covalent bond ratio `rho_e = d_e / (r_cov[s] + r_cov[r])`.
    Normalized by `rsqrt(z_s * z_r)` (`z_i = 1 + sum_{e: r_e=i} env_e`), guaranteeing exact zero-CoM
    (`sum_{i in b} dv_i == 0` including self-images `s=r, S!=0`), exact O(3) equivariance, exact
    `2x2x2` supercell invariance, and bit-identical Step-0 warm-start from `V2.7 Cycle 02`.
    """

    def __init__(
        self,
        scalar_dim: int = 256,
        cond_dim: int = 256,
        hidden_dim: int = 128,
        cutoff: float = 4.5,
        polynomial_p: float = 6.0,
    ) -> None:
        super().__init__()
        self.scalar_dim = int(scalar_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)
        self.polynomial_p = float(polynomial_p)

        self.node_proj = nn.Linear(scalar_dim + cond_dim, hidden_dim, bias=False)
        self.edge_proj = nn.Linear(scalar_dim, hidden_dim, bias=False)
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

    def forward(
        self,
        node_scalars: torch.Tensor,
        cond_node: torch.Tensor,
        v_node: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        displacements: torch.Tensor,
        edge_scalars_full: torch.Tensor,
        atom_cov_radii: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        work_dt = torch.float64 if displacements.dtype == torch.float64 else torch.float32
        if num_nodes == 0 or senders.numel() == 0:
            return torch.zeros((num_nodes, 3), dtype=work_dt, device=node_scalars.device)

        p_dtype = self.out_proj.weight.dtype
        with torch.amp.autocast("cuda", enabled=False):
            disp_w = displacements.to(work_dt)
            disp_sq = torch.sum(disp_w * disp_w, dim=-1)
            d_all = torch.sqrt(disp_sq + 1e-12)
            mask = (disp_sq > 1e-12) & (d_all < self.cutoff)
            if not mask.any():
                return torch.zeros((num_nodes, 3), dtype=work_dt, device=node_scalars.device)

            s_e = senders[mask]
            r_e = receivers[mask]
            disp_e = disp_w[mask]
            d_e = d_all[mask].clamp_min(1e-6)
            r_hat_e = disp_e / d_e.unsqueeze(-1)

            env_e = polynomial_cutoff(d_e, self.cutoff, p=self.polynomial_p)
            z_deg = torch.ones((num_nodes,), dtype=work_dt, device=node_scalars.device)
            z_deg.index_add_(0, r_e, env_e)
            coord_norm_e = torch.rsqrt(z_deg.index_select(0, s_e) * z_deg.index_select(0, r_e))

            v_w = v_node.to(work_dt)
            v_diff = v_w.index_select(0, s_e) - v_w.index_select(0, r_e)
            v_par = torch.sum(v_diff * r_hat_e, dim=-1)
            v_mag = torch.sqrt(torch.sum(v_w * v_w, dim=-1) + 1e-12)
            log_v_sum = torch.log1p(v_mag.index_select(0, s_e)) + torch.log1p(v_mag.index_select(0, r_e))

            cov_sum = (
                atom_cov_radii.to(work_dt).index_select(0, s_e)
                + atom_cov_radii.to(work_dt).index_select(0, r_e)
            ).clamp_min(0.60)
            rho_cov = d_e / cov_sum

            phys_feat = torch.stack(
                [
                    v_par,
                    torch.sqrt(v_par * v_par + 1e-12),
                    torch.asinh(v_par),
                    log_v_sum,
                    d_e / self.cutoff,
                    rho_cov,
                ],
                dim=-1,
            ).to(p_dtype)

            node_h = self.node_proj(torch.cat([node_scalars.to(p_dtype), cond_node.to(p_dtype)], dim=-1))
            sym_node_h = node_h.index_select(0, s_e) + node_h.index_select(0, r_e)
            es_h = self.edge_proj(edge_scalars_full[mask].to(p_dtype))

            h_e = self.in_mlp(sym_node_h + es_h + self.phys_proj(phys_feat))
            alpha_e = self.out_proj(h_e).squeeze(-1).to(work_dt)

            coeff_e = (alpha_e * coord_norm_e * env_e).unsqueeze(-1)
            msg_vec = coeff_e * r_hat_e
            dv_edge = torch.zeros((num_nodes, 3), dtype=work_dt, device=node_scalars.device)
            dv_edge.index_add_(0, r_e, msg_vec)
        return dv_edge


class ProphetFlowModel(nn.Module):
    """1-Step & Shortcut Crystal Flow Matching Model built on MCSD (Prophet-06)."""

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
        use_kernel: Optional[bool] = None,
        model_name: str = "prophet-06",
        cond_dim: int = 256,
        enable_edge_spring: bool = False,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_wyckoff_seed: bool = False,
        wyckoff_seed_amp_A: float = 0.0015,
        wyckoff_shear_amp: float = 5.0e-4,
        fp32_sh_and_step: bool = False,
    ) -> None:
        super().__init__()
        if use_kernel is None:
            use_kernel = torch.cuda.is_available()
        self.use_kernel = bool(use_kernel)
        self.n_species = int(n_species)
        self.lmax = int(lmax)
        self.n_layers = int(n_layers)
        self.cutoffs = [float(c) for c in cutoffs]
        self.max_cutoff = max(self.cutoffs)
        self.radial_basis_size = int(radial_basis_size)
        self.radial_polynomial_p = float(radial_polynomial_p)
        self.model_name = model_name
        self.cond_dim = int(cond_dim)
        self.enable_edge_spring = bool(enable_edge_spring)
        self.edge_spring_cutoff = float(edge_spring_cutoff)
        self.edge_spring_hidden_dim = int(edge_spring_hidden_dim)
        self.enable_wyckoff_seed = bool(enable_wyckoff_seed)
        self.wyckoff_seed_amp_A = float(wyckoff_seed_amp_A)
        self.wyckoff_shear_amp = float(wyckoff_shear_amp)
        self.fp32_sh_and_step = bool(fp32_sh_and_step)

        self.hidden_irreps_str = str(hidden_irreps)
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.sh_irreps = o3.Irreps.spherical_harmonics(self.lmax)
        scalar_dim = self.hidden_irreps.filter(keep=["0e"]).num_irreps
        self.scalar_dim = scalar_dim
        input_irreps = o3.Irreps(f"{scalar_dim}x0e")

        if atomic_numbers is None:
            # Exact 89-element table from prophet-oame-mbd.pt
            atomic_numbers = list(range(1, 84)) + [89, 90, 91, 92, 93, 94]
        self.atomic_numbers = [int(z) for z in atomic_numbers]
        zmap = torch.full((119,), -1, dtype=torch.long)
        for idx, z in enumerate(self.atomic_numbers):
            zmap[z] = idx
        self.register_buffer("z2species", zmap, persistent=True)

        cov_list = [
            float(_ASE_COVALENT_RADII[z]) if (0 <= z < len(_ASE_COVALENT_RADII) and _ASE_COVALENT_RADII[z] > 0.1) else 1.20
            for z in self.atomic_numbers
        ]
        self.register_buffer("species_cov_radii", torch.tensor(cov_list, dtype=torch.float32), persistent=False)

        # Input radial & species embeddings (exact Prophet names for 100% state_dict match)
        self.node_z_emb_fn1 = nn.Embedding(self.n_species, scalar_dim)
        self.node_z_emb_fn2 = nn.Embedding(self.n_species, scalar_dim)
        self.rbf_proj1 = nn.ModuleList([nn.Linear(self.radial_basis_size, scalar_dim) for _ in self.cutoffs])
        self.rbf_proj2 = nn.ModuleList([nn.Linear(self.radial_basis_size, scalar_dim) for _ in self.cutoffs])
        self.mc_proj = ScalarMLP(scalar_dim * len(self.cutoffs), scalar_dim, scalar_dim)
        self.update_mlp = ScalarMLP(scalar_dim * 2, scalar_dim, scalar_dim)
        if self.model_name == "prophet-06":
            self.edge_radial_fn = nn.ModuleList(
                [GaussianSmearing(0.0, c, self.radial_basis_size, 2.0) for c in self.cutoffs]
            )

        # Completion ratio conditioning
        self.completion_embedder = CompletionEmbedder(embed_dim=cond_dim)
        self.init_cond_proj = nn.Linear(cond_dim, scalar_dim)
        nn.init.zeros_(self.init_cond_proj.weight)
        nn.init.zeros_(self.init_cond_proj.bias)

        # All L_S blocks preserve full hidden_irreps (fixing Prophet layers[9] 0e truncation!)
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
                    cond_dim=cond_dim,
                )
                for i in range(self.n_layers)
            ]
        )

        vec_ch = self.hidden_irreps.count("1o") or 96
        strain_ch = self.hidden_irreps.count("2e") or 64
        self.velocity_x_head = DirectVelocityXHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=scalar_dim,
            cond_dim=cond_dim,
            vec_channels=vec_ch,
        )
        self.strain_head = DirectStrainVelocityHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=scalar_dim,
            cond_dim=cond_dim,
            strain_channels=strain_ch,
        )
        self.aux_energy_head = AuxEnergyHead(
            scalar_dim=scalar_dim,
            n_species=self.n_species,
            shift=shift,
            scale=scale,
            atom_energies=atom_energies,
        )
        self.edge_spring_head: Optional[MacroPairwiseEdgeSpringHead]
        if self.enable_edge_spring:
            if self.edge_spring_cutoff > self.max_cutoff:
                raise ValueError(
                    f"edge_spring_cutoff ({self.edge_spring_cutoff}) must be <= max_cutoff ({self.max_cutoff})"
                )
            self.edge_spring_head = MacroPairwiseEdgeSpringHead(
                scalar_dim=scalar_dim,
                cond_dim=cond_dim,
                hidden_dim=self.edge_spring_hidden_dim,
                cutoff=self.edge_spring_cutoff,
                polynomial_p=self.radial_polynomial_p,
            )
        else:
            self.edge_spring_head = None

    def load_state_dict_compat(
        self,
        state_dict: Dict[str, torch.Tensor],
        use_kernel: Optional[bool] = None,
        allow_missing_v33_heads: bool = False,
    ) -> None:
        """Loads `ProphetFlowModel` state_dict across GPU `use_kernel` / CPU `e3nn` and V2.7 -> V3.3 warm-start."""
        eff_kernel = self.use_kernel if use_kernel is None else bool(use_kernel)
        cleaned = {}
        for k, v in state_dict.items():
            if k == "n_averaged":
                continue
            nk = k[7:] if k.startswith("module.") else k
            if nk == "species_cov_radii":
                continue
            cleaned[nk] = v
        filtered = {k: v for k, v in cleaned.items() if ".tp." not in k}
        if eff_kernel and not allow_missing_v33_heads:
            self.load_state_dict(filtered, strict=True)
        else:
            missing, unexpected = self.load_state_dict(filtered, strict=False)
            allowed_prefixes = ("edge_spring_head.",) if allow_missing_v33_heads else ()
            bad_missing = [
                k for k in missing
                if (eff_kernel or ".tp." not in k) and not k.startswith(allowed_prefixes)
            ]
            if bad_missing or unexpected:
                raise RuntimeError(f"ProphetFlowModel state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    def map_atomic_numbers(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """Map raw Z in [1..94] to Prophet species index [0..88] on device."""
        mapped = self.z2species[atomic_numbers.long()]
        if (mapped < 0).any():
            bad = torch.unique(atomic_numbers[mapped < 0]).tolist()
            raise ValueError(f"Unsupported atomic numbers for Prophet: {bad}")
        return mapped

    @staticmethod
    def select_teacher_layer_indices(n_student_layers: int, n_teacher_full_layers: int = 9) -> List[int]:
        """Select depth-strided full-equivariant teacher layers (0..8 in Prophet-10L)."""
        if n_student_layers == 6 and n_teacher_full_layers == 9:
            return [0, 2, 4, 6, 7, 8]
        if n_student_layers == 1:
            return [0]
        usable = min(n_student_layers, n_teacher_full_layers)
        middle_and_end = np.linspace(1, n_teacher_full_layers - 1, usable - 1).round().astype(int).tolist()
        return [0] + middle_and_end

    def load_pretrained_prophet_weights(
        self,
        ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
    ) -> Dict[str, Any]:
        """Warm-start embeddings, radial basis, MCSD blocks, and AuxEnergyHead from Prophet."""
        with open(ckpt_path, "rb") as f:
            cfg = json.loads(f.readline().decode())
            raw_sd = torch.load(io.BytesIO(f.read()), map_location="cpu")
        raw_sd = {k: v for k, v in raw_sd.items() if ".tp." not in k}

        new_sd: Dict[str, torch.Tensor] = {}
        # 1. Copy stem modules identically
        stem_prefixes = (
            "node_z_emb_fn1.",
            "node_z_emb_fn2.",
            "rbf_proj1.",
            "rbf_proj2.",
            "mc_proj.",
            "update_mlp.",
            "edge_radial_fn.",
        )
        for k, v in raw_sd.items():
            if k.startswith(stem_prefixes):
                new_sd[k] = v

        # 2. Copy readout & atom_energies into aux_energy_head
        if "readout.weight" in raw_sd:
            new_sd["aux_energy_head.readout.weight"] = raw_sd["readout.weight"]
        if "atom_energies" in raw_sd:
            new_sd["aux_energy_head.atom_energies"] = raw_sd["atom_energies"]
        self.aux_energy_head.shift = float(cfg.get("shift", self.aux_energy_head.shift))
        self.aux_energy_head.scale = float(cfg.get("scale", self.aux_energy_head.scale))

        # 3. Depth-strided copy from full-equivariant teacher layers (0..8)
        n_teacher_full = int(cfg.get("n_layers", 10)) - 1  # layers[0..8] keep full lmax=4 irreps!
        src_indices = self.select_teacher_layer_indices(self.n_layers, n_teacher_full)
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

        # If n_layers > 9 (e.g. 10L student), initialize extra tail layers (layer 9) as gentle residual
        for extra_idx in range(len(src_indices), self.n_layers):
            with torch.no_grad():
                self.layers[extra_idx].mix_irreps.weight.mul_(0.02)
                self.layers[extra_idx].mix_scalars.weight.mul_(0.02)
                if self.layers[extra_idx].mix_scalars.bias is not None:
                    self.layers[extra_idx].mix_scalars.bias.zero_()

        missing, unexpected = self.load_state_dict(new_sd, strict=False)
        # Verify zero missing pretrained keys on the mapped layers (only AdaLN & new heads are missing)
        unmapped_core = [
            k
            for k in missing
            if k.startswith(("node_z_emb", "rbf_proj", "mc_proj", "update_mlp", "edge_radial_fn"))
            or (
                k.startswith("layers.")
                and int(k.split(".")[1]) < len(src_indices)
                and "ada_proj" not in k
            )
        ]
        if unmapped_core:
            raise RuntimeError(f"Unexpected missing core Prophet weights during warm-start: {unmapped_core}")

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
        use_kernel: Optional[bool] = None,
        device: Optional[Union[str, torch.device]] = None,
        enable_edge_spring: bool = False,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_wyckoff_seed: bool = False,
        wyckoff_seed_amp_A: float = 0.0015,
        wyckoff_shear_amp: float = 5.0e-4,
        fp32_sh_and_step: bool = False,
    ) -> "ProphetFlowModel":
        """Construct MCSD-Flow (default 6L or 10L) and warm-start from prophet-oame-mbd.pt."""
        with open(ckpt_path, "rb") as f:
            cfg = json.loads(f.readline().decode())
        atomic_nums = [int(z) for z in cfg["atomic_numbers"]]
        atom_energies = [float(cfg["atom_energies"][str(z)]) for z in atomic_nums]

        if device is not None and torch.device(device).type != "cuda":
            use_kernel = False
        elif use_kernel is None:
            use_kernel = torch.cuda.is_available()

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
            use_kernel=use_kernel,
            model_name=cfg.get("model_name", "prophet-06"),
            cond_dim=cond_dim,
            enable_edge_spring=enable_edge_spring,
            edge_spring_cutoff=edge_spring_cutoff,
            edge_spring_hidden_dim=edge_spring_hidden_dim,
            enable_wyckoff_seed=enable_wyckoff_seed,
            wyckoff_seed_amp_A=wyckoff_seed_amp_A,
            wyckoff_shear_amp=wyckoff_shear_amp,
            fp32_sh_and_step=fp32_sh_and_step,
        )
        model.load_pretrained_prophet_weights(ckpt_path)
        if device is not None:
            model = model.to(device)
        return model

    @staticmethod
    def _composition_hash_seed(species_graph: torch.Tensor) -> int:
        """Deterministic permutation-invariant seed from a single crystal's species multiset."""
        sp_sorted = torch.sort(species_graph.detach())[0].cpu().tolist()
        h = 2166136261
        for idx, s in enumerate(sp_sorted):
            h = ((h ^ ((idx + 1) * 16777619 + int(s) * 374761393)) * 1099511628211) & 0x7FFFFFFF
        return max(1, int(h))

    def _maybe_build_wyckoff_probed_graph(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam_tensor: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        displacements: torch.Tensor,
        target_disp_hint: Optional[torch.Tensor] = None,
        target_strain_hint: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Training-only coset-aligned internal probe unlocking Schur's Lemma `1o`/`2e` zero subspaces
        on Wyckoff special sites (including multi-Wyckoff crystals) ONLY at `lam < 0.99` when the
        ground-truth target actually breaks symmetry. Strictly inactive (`None`) at `eval()`, preserving
        100% exact O(3) x T^3 x S_N x Supercell equivariance and `moyo` space-group symmetry."""
        if not self.training or (target_disp_hint is None and target_strain_hint is None):
            return None, None, None
        B = int(cell.shape[0])
        N = int(species.shape[0])
        if B == 0 or N == 0 or senders.numel() == 0:
            return None, None, None

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            lam_gate = torch.clamp(2.0 * (1.0 - lam_tensor.to(torch.float32)), min=0.0, max=1.0)
            if float(lam_gate.max().item()) <= 1e-6:
                return None, None, None

            disp_f32 = displacements.to(torch.float32)
            d_sq = torch.sum(disp_f32 * disp_f32, dim=-1)
            d_all = torch.sqrt(d_sq + 1e-12)
            m_wy = (d_sq > 1e-10) & (d_all < 5.0)
            if not m_wy.any():
                return None, None, None

            r_m = receivers[m_wy]
            disp_m = disp_f32[m_wy]
            d_m = d_all[m_wy].clamp_min(1e-6)
            w_m = torch.clamp(1.0 - d_m / 5.0, min=0.0).square()

            counts_b = torch.bincount(batch, minlength=B)
            p_star = torch.zeros((N, 3), dtype=torch.float32, device=frac_coords.device)
            p_star.index_add_(0, r_m, w_m.unsqueeze(-1) * disp_m)
            p_norm = torch.sqrt(torch.sum(p_star * p_star, dim=-1) + 1e-18)

            # Per-atom Wyckoff inversion-center gate (unlocks both single-Wyckoff and multi-Wyckoff crystals!)
            if target_disp_hint is not None and target_disp_hint.shape == (N, 3):
                tgt_d = target_disp_hint.detach().to(torch.float32)
                tgt_sq_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
                tgt_sq_b.index_add_(0, batch, torch.sum(tgt_d * tgt_d, dim=-1))
                tgt_rms_b = torch.sqrt(tgt_sq_b / counts_b.clamp_min(1).to(torch.float32) + 1e-12)
                has_symbreak_disp_b = (tgt_rms_b > 0.015).to(torch.float32)
                g_pol_atom = (
                    torch.exp(-((p_norm / 1.0e-4) ** 2))
                    * (lam_gate * (counts_b >= 2).to(torch.float32) * has_symbreak_disp_b).index_select(0, batch)
                )
            else:
                tgt_d = None
                g_pol_atom = torch.zeros((N,), dtype=torch.float32, device=frac_coords.device)

            if self.wyckoff_shear_amp > 0.0 and target_strain_hint is not None and target_strain_hint.shape == (B, 3, 3):
                tgt_s = target_strain_hint.detach().to(torch.float32)
                eye3 = torch.eye(3, dtype=torch.float32, device=frac_coords.device).unsqueeze(0)
                tgt_tr = torch.diagonal(tgt_s, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / 3.0
                tgt_dev = tgt_s - tgt_tr * eye3
                tgt_s_frob = torch.sqrt(torch.sum(tgt_dev.reshape(B, 9) ** 2, dim=-1) + 1e-18)

                r_hat_m = disp_m / d_m.unsqueeze(-1)
                q_edge = w_m.view(-1, 1, 1) * (
                    r_hat_m.unsqueeze(-1) * r_hat_m.unsqueeze(-2) - (1.0 / 3.0) * eye3
                )
                q_star = torch.zeros((N, 9), dtype=torch.float32, device=frac_coords.device)
                q_star.index_add_(0, r_m, q_edge.reshape(-1, 9))
                q_norm = torch.sqrt(torch.sum(q_star * q_star, dim=-1) + 1e-18)
                q_star_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
                q_star_b.scatter_reduce_(0, batch, q_norm, reduce="amax", include_self=True)
                g_quad = torch.exp(-((q_star_b / 1.0e-4) ** 2)) * lam_gate * (tgt_s_frob > 0.003).to(torch.float32)
            else:
                tgt_dev = None
                g_quad = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)

            if float(g_pol_atom.max().item()) < 1e-6 and float(g_quad.max().item()) < 1e-6:
                return None, None, None

            z_raw = torch.randn((N, 3), dtype=torch.float32, device=frac_coords.device)
            z_masked = project_zero_com(g_pol_atom.unsqueeze(-1) * z_raw, batch=batch, num_graphs=B)
            active_cnt_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
            active_cnt_b.index_add_(0, batch, (g_pol_atom > 1e-4).to(torch.float32))
            sq_x_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
            sq_x_b.index_add_(0, batch, torch.sum(z_masked * z_masked, dim=-1))
            rms_x_b = torch.sqrt(sq_x_b / active_cnt_b.clamp_min(1.0) + 1e-12)
            has_pol_b = sq_x_b > 1e-10
            z_unit = torch.where(
                has_pol_b.index_select(0, batch).unsqueeze(-1),
                z_masked / rms_x_b.index_select(0, batch).unsqueeze(-1).clamp_min(1e-6),
                torch.zeros_like(z_masked),
            )

            if tgt_d is not None:
                dot_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
                dot_b.index_add_(0, batch, torch.sum(z_unit * tgt_d, dim=-1))
                sign_x_b = torch.where(
                    dot_b < 0.0,
                    torch.full((B,), -1.0, dtype=torch.float32, device=frac_coords.device),
                    torch.ones((B,), dtype=torch.float32, device=frac_coords.device),
                )
                z_unit = z_unit * sign_x_b.index_select(0, batch).unsqueeze(-1)

            g_pol_max_b = torch.zeros((B,), dtype=torch.float32, device=frac_coords.device)
            g_pol_max_b.scatter_reduce_(0, batch, g_pol_atom, reduce="amax", include_self=True)
            delta_x_probe = (self.wyckoff_seed_amp_A * g_pol_max_b).index_select(0, batch).unsqueeze(-1) * z_unit

            z_eps = torch.randn((B, 3, 3), dtype=torch.float32, device=frac_coords.device)
            s_sym = 0.5 * (z_eps + z_eps.transpose(-1, -2))
            tr_s = torch.diagonal(s_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / 3.0
            s_dev = s_sym - tr_s * torch.eye(3, dtype=torch.float32, device=frac_coords.device).unsqueeze(0)
            s_frob = torch.sqrt(torch.sum(s_dev.reshape(B, 9) ** 2, dim=-1) + 1e-12).clamp_min(1e-6)
            s_dev = s_dev / s_frob.view(B, 1, 1)

            if tgt_dev is not None:
                dot_s = torch.sum((s_dev * tgt_dev).reshape(B, 9), dim=-1)
                sign_s_b = torch.where(
                    dot_s < 0.0,
                    torch.full((B,), -1.0, dtype=torch.float32, device=frac_coords.device),
                    torch.ones((B,), dtype=torch.float32, device=frac_coords.device),
                )
                s_dev = s_dev * sign_s_b.view(B, 1, 1)

            delta_eps_probe = (self.wyckoff_shear_amp * g_quad).view(B, 1, 1) * s_dev

            lam_unit = torch.ones((B,), dtype=torch.float32, device=frac_coords.device)
            frac_probe = step_fractional_coords(
                frac_coords=frac_coords.to(torch.float32),
                w_cart=delta_x_probe,
                cell=cell.to(torch.float32),
                lam=lam_unit,
                batch=batch,
                num_graphs=B,
                wrap=True,
            ).to(frac_coords.dtype)
            cell_probe = exp_strain_step(
                cell=cell.to(torch.float32),
                w_strain=delta_eps_probe,
                lam=lam_unit,
            ).to(cell.dtype)

            return build_pbc_radius_graph(
                frac_coords=frac_probe,
                cell=cell_probe,
                batch=batch,
                cutoff=self.max_cutoff,
                num_graphs=B,
            )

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
        target_disp_hint: Optional[torch.Tensor] = None,
        target_strain_hint: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run 1 forward pass (ZERO autograd!) to predict crystal flow vectors & next crystal state."""
        N = species.shape[0]
        B = cell.shape[0]
        device = frac_coords.device
        in_dtype = frac_coords.dtype
        p_dtype = self.node_z_emb_fn1.weight.dtype

        if not isinstance(lam, torch.Tensor):
            lam_tensor = torch.full((B,), float(lam), dtype=torch.float32, device=device)
        elif lam.dim() == 0:
            lam_tensor = lam.expand(B).to(device=device, dtype=torch.float32)
        else:
            lam_tensor = lam.to(device=device, dtype=torch.float32)

        has_explicit_edges = (edge_index is not None and edge_shifts is not None)
        if not has_explicit_edges:
            edge_index, edge_shifts, displacements = build_pbc_radius_graph(
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                cutoff=self.max_cutoff,
                num_graphs=B,
            )
        else:
            assert edge_index is not None and edge_shifts is not None
            senders, receivers = edge_index[0], edge_index[1]
            work_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
            df_diff = (
                frac_coords.to(work_dt)[senders]
                - frac_coords.to(work_dt)[receivers]
                + edge_shifts.to(work_dt)
            )
            edge_cells = cell.to(work_dt).index_select(0, batch.index_select(0, receivers))
            displacements = torch.bmm(df_diff.unsqueeze(-2), edge_cells).squeeze(-2).to(in_dtype)

        senders, receivers = edge_index[0], edge_index[1]

        if self.enable_wyckoff_seed and not has_explicit_edges:
            ei_p, es_p, disp_pr = self._maybe_build_wyckoff_probed_graph(
                species=species,
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                lam_tensor=lam_tensor,
                senders=senders,
                receivers=receivers,
                displacements=displacements,
                target_disp_hint=target_disp_hint,
                target_strain_hint=target_strain_hint,
            )
            if ei_p is not None and disp_pr is not None:
                edge_index, edge_shifts, displacements = ei_p, es_p, disp_pr
                senders, receivers = edge_index[0], edge_index[1]

        disp_p = displacements.to(p_dtype)

        # 2. Stem scalar embeddings (exact Prophet multi-cutoff radial stem)
        node_z1 = self.node_z_emb_fn1(species)
        node_z2 = self.node_z_emb_fn2(species)
        edge_distance = torch.linalg.norm(
            displacements.to(torch.float32) if self.fp32_sh_and_step else disp_p,
            ord=2,
            dim=-1,
        ).to(p_dtype)
        medge_masks = [edge_distance < c for c in self.cutoffs]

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

        # Completion ratio conditioning
        cond_graph = self.completion_embedder(lam_tensor)  # (B, cond_dim)
        cond_node = cond_graph.index_select(0, batch)  # (N, cond_dim)
        node_scalars = node_scalars + self.init_cond_proj(cond_node)

        multi_edge_scalars = []
        medge_envelopes = []
        edge_scalars_full_last: Optional[torch.Tensor] = None
        last_cutoff_idx = len(self.cutoffs) - 1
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
            if self.edge_spring_head is not None and i == last_cutoff_idx:
                edge_scalars_full_last = torch.zeros(
                    (senders.numel(), es.shape[-1]), dtype=es.dtype, device=device
                )
                edge_scalars_full_last[m] = es

        if self.fp32_sh_and_step:
            sh_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                sh = o3.spherical_harmonics(
                    self.sh_irreps,
                    displacements.to(sh_dt),
                    normalize=True,
                    normalization="component",
                ).to(p_dtype)
        else:
            sh = o3.spherical_harmonics(
                self.sh_irreps,
                disp_p,
                normalize=True,
                normalization="component",
            )

        # 3. Equivariant MCSD message-passing blocks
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

        # 4. Direct O(3)-equivariant readout heads (NO autograd!)
        w_cart = self.velocity_x_head(
            node_scalars=node_scalars,
            node_irreps=node_irreps,
            cond_node=cond_node,
            batch=batch,
            num_graphs=B,
        )
        if self.edge_spring_head is not None and edge_scalars_full_last is not None:
            atom_cov = self.species_cov_radii.index_select(0, species)
            dv_edge = self.edge_spring_head(
                node_scalars=node_scalars,
                cond_node=cond_node,
                v_node=w_cart,
                senders=senders,
                receivers=receivers,
                displacements=displacements,
                edge_scalars_full=edge_scalars_full_last,
                atom_cov_radii=atom_cov,
                num_nodes=N,
            )
            w_cart = w_cart.to(dv_edge.dtype) + dv_edge

        w_strain = self.strain_head(
            node_scalars=node_scalars,
            node_irreps=node_irreps,
            cond_node=cond_node,
            batch=batch,
            num_graphs=B,
        )
        aux_e = self.aux_energy_head(
            node_scalars=node_scalars,
            species=species,
            batch=batch,
            num_graphs=B,
        ).to(in_dtype)

        if self.fp32_sh_and_step:
            step_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                w_cart_step = w_cart.to(step_dt)
                w_strain_step = w_strain.to(step_dt)
                frac_next_unwrap = step_fractional_coords(
                    frac_coords=frac_coords.to(step_dt),
                    w_cart=w_cart_step,
                    cell=cell.to(step_dt),
                    lam=lam_tensor.to(step_dt),
                    batch=batch,
                    num_graphs=B,
                    wrap=False,
                )
                frac_next = mod_unit_interval(frac_next_unwrap).to(in_dtype)
                frac_next_unwrap = frac_next_unwrap.to(in_dtype)
                cell_next = exp_strain_step(
                    cell=cell.to(step_dt),
                    w_strain=w_strain_step,
                    lam=lam_tensor.to(step_dt),
                ).to(in_dtype)
                w_cart = w_cart_step.to(in_dtype)
                w_strain = w_strain_step.to(in_dtype)
        else:
            w_cart = w_cart.to(in_dtype)
            w_strain = w_strain.to(in_dtype)
            frac_next_unwrap = step_fractional_coords(
                frac_coords=frac_coords,
                w_cart=w_cart,
                cell=cell,
                lam=lam_tensor,
                batch=batch,
                num_graphs=B,
                wrap=False,
            )
            frac_next = mod_unit_interval(frac_next_unwrap)
            cell_next = exp_strain_step(
                cell=cell,
                w_strain=w_strain,
                lam=lam_tensor,
            )

        out: Dict[str, Any] = {
            "w_cart": w_cart,
            "w_strain": w_strain,
            "frac_next": frac_next,
            "frac_next_unwrap": frac_next_unwrap,
            "cell_next": cell_next,
            "aux_energy_per_atom": aux_e,
        }
        if return_hidden:
            out["hidden"] = hidden_dict
        return out
