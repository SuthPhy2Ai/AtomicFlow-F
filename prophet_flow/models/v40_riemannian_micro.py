"""`V4.0-RiemannianMicro`: Coarse-to-Fine Anisotropic Riemannian Metric Architecture (`0` Teacher FIRE Steps).

Implements four isolated, strictly backward-compatible Stage-2 (`Micro`) Riemannian upgrades on top of
`V30MicroRefinerModel` (`+62.0K` total parameters -> fits BOTH `57.75M < 62.44M` `V3.6-DualLoRA` AND
`31.18M < 31.22M = 0.5x Teacher` `V3.9-TailASVD` with bit-exact Step-0 warm-start parity!):
  1. Warped Semi-Direct Exponential Pullback on `(T^{3N}/T^3) \\rtimes Sym^+(3)`:
     `F_next = (F + lam * w_cart^o @ exp(-warp_coeff * lam * sym(w_strain.detach())) @ L^{-1}) mod 1`;
  2. O(3)-Equivariant Node-Local SPD Inverse Stiffness (`0e + 2e -> Sym^+(3)`, zero `eigh`, analytic `C^infty`)
     + Piezoelectric / Kleinman Internal-Strain Cross-Metric (`(16x1o + 16x3o) \\otimes (1x0e + 1x2e) -> 1x1o`);
  3. O(3)-Equivariant `6x6` Voigt SPD Cell Compliance (`2x0e + 2x2e + 1x4e -> Sym^+(6)` via Padé `matrix_exp`,
     unlocking `0e <-> 2e` hydrostatic-to-c/a-shear coupling in non-cubic crystals & `4e` cubic Zener anisotropy);
  4. Step-2 Singularity-Free `C^infty` Dual-Powell SPD Inverse BFGS Metric Update (`3x3` Node, `6x6` Cell, `1x1` Bond).
"""

from __future__ import annotations

import functools
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from e3nn.io import CartesianTensor

from prophet_flow._vendor.prophet.layer_norm import RMSLayerNorm

from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    mod_unit_interval,
    project_zero_com,
    scatter_mean_atoms,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step, symmetrize_3x3
from prophet_flow.models.mcsd_flow_backbone import DEFAULT_PROPHET_CKPT, build_pbc_radius_graph
from prophet_flow.models.v30_micro_refiner import (
    EV_PER_A3_TO_GPA,
    ForceConditionedTrustRegionXHead,
    PairwiseEdgeSpringHead,
    StressConditionedTrustRegionStrainHead,
    V30MicroRefinerModel,
    bessel_basis,
    polynomial_cutoff,
    scatter,
)
from prophet_flow.models.v35_blocklora_micro import (
    _clean_checkpoint_sd,
    verify_compact_blocklora_checkpoint_dict,
)


@functools.lru_cache(maxsize=4)
def _cached_orthonormal_elast_bases() -> Tuple[o3.Irreps, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes orthonormal `Sym(3)` (`6x3x3`), traceless `2e` (`5x3x3`), and `Sym(6)` Voigt (`21x6x6`) bases in FP64."""
    with torch.no_grad():
        ct_sym = CartesianTensor("ij=ji")
        ct_elast = CartesianTensor("ijkl=jikl=ijlk=klij")
        b6 = ct_sym.to_cartesian(torch.eye(6, dtype=torch.float64))  # (6, 3, 3)
        b6 = 0.5 * (b6 + b6.transpose(-1, -2))
        eye3 = torch.eye(3, dtype=torch.float64)
        tr_b2e = torch.diagonal(b6[1:], dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        b2e = b6[1:] - tr_b2e * eye3  # exact traceless (5, 3, 3)

        e21 = ct_elast.to_cartesian(torch.eye(21, dtype=torch.float64))  # (21, 3, 3, 3, 3)
        v21 = torch.einsum("uijkl,aij,bkl->uab", e21, b6, b6)            # (21, 6, 6)
        v21 = 0.5 * (v21 + v21.transpose(-1, -2))
    return o3.Irreps(ct_elast), b6.contiguous(), b2e.contiguous(), v21.contiguous()


def _find_irrep_slice(irreps: o3.Irreps, target_ir_str: str) -> Tuple[int, int, int]:
    """Returns `(start_idx, stop_idx, multiplicity)` for a unique irrep block (e.g. `'2e'` or `'4e'`)."""
    for sl, (mul, ir) in zip(irreps.slices(), irreps):
        if str(ir) == target_ir_str:
            return int(sl.start), int(sl.stop), int(mul)
    return 0, 0, 0


def _sinc_tanh_from_sq(x_sq: torch.Tensor) -> torch.Tensor:
    """C^infty analytic `tanh(sqrt(s)) / sqrt(s)` for `s >= 0` with zero `0/0` singularity at `s = 0`."""
    s = x_sq.clamp_min(0.0)
    poly = 1.0 - (1.0 / 3.0) * s + (2.0 / 15.0) * (s * s) - (17.0 / 315.0) * (s * s * s)
    root = torch.sqrt(s.clamp_min(1e-12))
    exact = torch.tanh(root) / root
    return torch.where(s < 1e-6, poly, exact)


def _clamp_sym_strain_frob(delta_sigma: torch.Tensor, max_abs_strain: float = 4.0) -> torch.Tensor:
    """Matches `exp_strain_step`'s C^2 O(3)-equivariant Frobenius radial saturation."""
    if max_abs_strain is not None and max_abs_strain > 0.0:
        r0 = 0.5 * float(max_abs_strain)
        span = float(max_abs_strain) - r0
        frob_sq = torch.sum(delta_sigma.reshape(-1, 9) ** 2, dim=-1)
        frob = torch.sqrt(frob_sq + 1e-24).view(-1, 1, 1)
        excess = (frob - r0).clamp_min(0.0)
        clamped = r0 + span * torch.tanh(excess / max(span, 1e-6))
        scale = torch.where(frob > r0, clamped / frob.clamp_min(1e-12), torch.ones_like(frob))
        return delta_sigma * scale
    return delta_sigma


def step_fractional_coords_warped(
    frac_coords: torch.Tensor,
    w_cart: torch.Tensor,
    cell: torch.Tensor,
    w_strain: Optional[torch.Tensor] = None,
    lam: Union[float, torch.Tensor] = 1.0,
    warp_coeff: Union[float, torch.Tensor] = 0.5,
    max_abs_strain: float = 4.0,
    detach_strain_in_pullback: bool = True,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
    wrap: bool = True,
) -> torch.Tensor:
    """Semi-direct midpoint co-frame pullback `F_next = (F + lam * w_cart^o @ exp(-warp_coeff * lam * S) @ L^{-1}) mod 1`.

    Preserves exact O(3) invariance (including `det(Q) = -1`) and exact `2x2x2` supercell equivariance.
    """
    if w_strain is None:
        return step_fractional_coords(
            frac_coords=frac_coords,
            w_cart=w_cart,
            cell=cell,
            lam=lam,
            batch=batch,
            num_graphs=num_graphs,
            wrap=wrap,
        )
    if isinstance(warp_coeff, (int, float)) and abs(float(warp_coeff)) < 1e-12:
        return step_fractional_coords(
            frac_coords=frac_coords,
            w_cart=w_cart,
            cell=cell,
            lam=lam,
            batch=batch,
            num_graphs=num_graphs,
            wrap=wrap,
        )

    orig_dtype = frac_coords.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast("cuda", enabled=False):
        w_zero = project_zero_com(w_cart, batch=batch, num_graphs=num_graphs).to(work_dtype)
        cell64 = cell.to(torch.float64)
        ws_src = w_strain.detach() if detach_strain_in_pullback else w_strain
        s64 = symmetrize_3x3(ws_src.to(torch.float64))
        if s64.dim() == 2:
            s64 = s64.unsqueeze(0)
            squeeze_cell = cell64.dim() == 2
            if squeeze_cell:
                cell64 = cell64.unsqueeze(0)
        else:
            squeeze_cell = False

        if isinstance(lam, torch.Tensor):
            lam64 = lam.to(torch.float64).view(-1, 1, 1)
            ds64 = lam64 * s64
        else:
            ds64 = float(lam) * s64

        ds64 = _clamp_sym_strain_frob(ds64, max_abs_strain=max_abs_strain)
        wc64 = warp_coeff.to(torch.float64).view(-1, 1, 1) if isinstance(warp_coeff, torch.Tensor) else float(warp_coeff)
        exp_neg = symmetrize_3x3(torch.linalg.matrix_exp(-wc64 * ds64))
        # Solve L^T @ X^T = exp_neg^T = exp_neg => X = exp_neg @ L^{-1}
        coframe_inv = torch.linalg.solve(cell64.transpose(-1, -2), exp_neg).transpose(-1, -2).to(work_dtype)
        if squeeze_cell:
            coframe_inv = coframe_inv.squeeze(0)

        if batch is None:
            delta_f = w_zero @ coframe_inv if coframe_inv.dim() == 2 else torch.matmul(w_zero, coframe_inv)
            if isinstance(lam, torch.Tensor):
                lam_w = lam.to(work_dtype).view(*([1] * (delta_f.dim() - 1)), 1)
                delta_f = lam_w * delta_f
            else:
                delta_f = float(lam) * delta_f
        else:
            inv_per_atom = coframe_inv.index_select(0, batch)
            delta_f = torch.bmm(w_zero.unsqueeze(-2), inv_per_atom).squeeze(-2)
            if isinstance(lam, torch.Tensor):
                lam_atom = lam.to(work_dtype).index_select(0, batch).unsqueeze(-1)
                delta_f = lam_atom * delta_f
            else:
                delta_f = float(lam) * delta_f

        frac_next = frac_coords + delta_f.to(orig_dtype)
        return mod_unit_interval(frac_next) if wrap else frac_next


def compute_warped_cartesian_chord(
    frac_a: torch.Tensor,
    frac_b: torch.Tensor,
    cell_a: torch.Tensor,
    sigma_ab: torch.Tensor,
    lam: Union[float, torch.Tensor] = 1.0,
    warp_coeff: Union[float, torch.Tensor] = 0.5,
    max_abs_strain: float = 4.0,
    batch: Optional[torch.Tensor] = None,
    num_graphs: Optional[int] = None,
    num_iters: int = 2,
) -> torch.Tensor:
    """Exact dual midpoint chord `Delta R_mid(lam) = Delta F^o @ L_a @ exp(+warp_coeff * lam * Sigma_{a->b})`."""
    if isinstance(warp_coeff, (int, float)) and abs(float(warp_coeff)) < 1e-12:
        return compute_cartesian_chord(
            frac_a, frac_b, cell_a, batch=batch, num_graphs=num_graphs, num_iters=num_iters
        )
    with torch.amp.autocast("cuda", enabled=False):
        s64 = symmetrize_3x3(sigma_ab.to(torch.float64))
        if s64.dim() == 2:
            s64 = s64.unsqueeze(0)
            squeeze_c = cell_a.dim() == 2
            c64 = cell_a.to(torch.float64).unsqueeze(0) if squeeze_c else cell_a.to(torch.float64)
        else:
            squeeze_c = False
            c64 = cell_a.to(torch.float64)
        lam64 = lam.to(torch.float64).view(-1, 1, 1) if isinstance(lam, torch.Tensor) else float(lam)
        ds64 = _clamp_sym_strain_frob(lam64 * s64, max_abs_strain=max_abs_strain)
        wc64 = warp_coeff.to(torch.float64).view(-1, 1, 1) if isinstance(warp_coeff, torch.Tensor) else float(warp_coeff)
        stretch_mid = symmetrize_3x3(torch.linalg.matrix_exp(wc64 * ds64))
        cell_mid = c64 @ stretch_mid
        if squeeze_c:
            cell_mid = cell_mid.squeeze(0)
    return compute_cartesian_chord(
        frac_a, frac_b, cell_mid.to(cell_a.dtype), batch=batch, num_graphs=num_graphs, num_iters=num_iters
    )


def damped_spd_inverse_bfgs(
    H0: torch.Tensor,
    s: torch.Tensor,
    y: torch.Tensor,
    s_min: float = 1e-3,
    chi_0: float = 0.10,
    tau_chi: float = 0.10,
    theta_powell: float = 0.25,
    beta_max: float = 4.0,
    eps_reg: float = 1e-8,
) -> torch.Tensor:
    """C^infty singularity-free, O(3)-equivariant strictly SPD Dual-Powell Inverse BFGS update (`d=3` or `d=6`)."""
    d = H0.shape[-1]
    eye = torch.eye(d, dtype=H0.dtype, device=H0.device)
    q = torch.einsum("...ij,...j->...i", H0, y)
    s_sq = torch.sum(s * s, dim=-1)
    y_sq = torch.sum(y * y, dim=-1)
    q_sq = torch.sum(q * q, dim=-1)
    sy = torch.sum(s * y, dim=-1)
    yq = torch.sum(y * q, dim=-1).clamp_min(0.0) + eps_reg

    s_min_sq = float(s_min) * float(s_min)
    chi = sy / torch.sqrt((s_sq + s_min_sq) * (y_sq + eps_reg))
    w_curv = torch.sigmoid((chi - float(chi_0)) / float(tau_chi)) * (s_sq / (s_sq + s_min_sq))

    ratio_sq = s_sq / (float(beta_max) * float(beta_max) * (q_sq + eps_reg))
    s_hat = s * _sinc_tanh_from_sq(ratio_sq).unsqueeze(-1)
    shat_y = torch.sum(s_hat * y, dim=-1)

    tau_p = 0.10 * yq
    shortfall = tau_p * F.softplus((float(theta_powell) * yq - shat_y) / tau_p)
    num_t = (1.0 - float(theta_powell)) * yq
    theta = num_t / (num_t + shortfall)
    s_tilde = theta.unsqueeze(-1) * s_hat + (1.0 - theta).unsqueeze(-1) * q

    rho = 1.0 / (torch.sum(s_tilde * y, dim=-1).clamp_min(float(theta_powell) * yq) + eps_reg)
    v_left = eye - rho.unsqueeze(-1).unsqueeze(-1) * (s_tilde.unsqueeze(-1) * y.unsqueeze(-2))
    h_raw = v_left @ H0 @ v_left.transpose(-1, -2) + rho.unsqueeze(-1).unsqueeze(-1) * (
        s_tilde.unsqueeze(-1) * s_tilde.unsqueeze(-2)
    )
    h_raw = 0.5 * (h_raw + h_raw.transpose(-1, -2))
    w_m = w_curv.unsqueeze(-1).unsqueeze(-1)
    return (1.0 - w_m) * H0 + w_m * h_raw


class V40PairwiseEdgeSpringHead(PairwiseEdgeSpringHead):
    """Extends `PairwiseEdgeSpringHead` with optional Step-2 positive-definite bond secant compliance (`1` param)."""

    def __init__(
        self,
        scalar_dim: int = 256,
        cond_dim: int = 256,
        hidden_dim: int = 128,
        cutoff: float = 4.5,
        polynomial_p: float = 6.0,
        enable_secant_memory: bool = False,
        secant_gamma_bb: float = 0.02,
        enable_powell_bfgs: bool = False,
    ) -> None:
        super().__init__(
            scalar_dim=scalar_dim,
            cond_dim=cond_dim,
            hidden_dim=hidden_dim,
            cutoff=cutoff,
            polynomial_p=polynomial_p,
            enable_secant_memory=enable_secant_memory,
            secant_gamma_bb=secant_gamma_bb,
        )
        self.enable_powell_bfgs = bool(enable_powell_bfgs)
        if self.enable_powell_bfgs:
            self.gamma_bond_bfgs = nn.Parameter(torch.zeros(1))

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
        if not self.enable_powell_bfgs or prev_displacements is None or delta_u_prev is None or forces_prev is None:
            return super().forward(
                s_ffn=s_ffn,
                cond_node=cond_node,
                pred_forces=pred_forces,
                senders=senders,
                receivers=receivers,
                displacements=displacements,
                edge_scalars_full=edge_scalars_full,
                atom_cov_radii=atom_cov_radii,
                num_nodes=num_nodes,
                prev_displacements=prev_displacements,
                delta_u_prev=delta_u_prev,
                forces_prev=forces_prev,
            )

        base_du = super().forward(
            s_ffn=s_ffn,
            cond_node=cond_node,
            pred_forces=pred_forces,
            senders=senders,
            receivers=receivers,
            displacements=displacements,
            edge_scalars_full=edge_scalars_full,
            atom_cov_radii=atom_cov_radii,
            num_nodes=num_nodes,
            prev_displacements=prev_displacements,
            delta_u_prev=delta_u_prev,
            forces_prev=forces_prev,
        )
        work_dt = torch.float64 if displacements.dtype == torch.float64 else torch.float32
        if num_nodes == 0 or senders.numel() == 0:
            return base_du

        with torch.amp.autocast("cuda", enabled=False):
            disp_w = displacements.to(work_dt)
            disp_sq = torch.sum(disp_w * disp_w, dim=-1)
            d_all = torch.sqrt(disp_sq + 1e-12)
            mask = (disp_sq > 1e-12) & (d_all < self.cutoff)
            if not bool(mask.any()):
                return base_du

            s_e = senders[mask]
            r_e = receivers[mask]
            d_e = d_all[mask].clamp_min(1e-6)
            r_hat_e = disp_w[mask] / d_e.unsqueeze(-1)

            env_e = polynomial_cutoff(d_e, self.cutoff, p=self.polynomial_p)
            z_deg = torch.ones((num_nodes,), dtype=work_dt, device=s_ffn.device)
            z_deg.index_add_(0, r_e, env_e)
            coord_norm_e = torch.rsqrt(z_deg.index_select(0, s_e) * z_deg.index_select(0, r_e))

            f_w = pred_forces.to(work_dt)
            f_par_2 = torch.sum((f_w.index_select(0, s_e) - f_w.index_select(0, r_e)) * r_hat_e, dim=-1)

            prev_disp_e = prev_displacements.to(work_dt)[mask]
            d_prev_e = torch.sqrt(torch.sum(prev_disp_e * prev_disp_e, dim=-1) + 1e-12)
            r_hat_prev_e = prev_disp_e / d_prev_e.clamp_min(1e-6).unsqueeze(-1)
            f1_w = forces_prev.to(work_dt)
            f_par_1 = torch.sum((f1_w.index_select(0, s_e) - f1_w.index_select(0, r_e)) * r_hat_prev_e, dim=-1)
            s_d = d_e - d_prev_e
            y_d = -(f_par_2 - f_par_1)
            sy = s_d * y_d

            s_sq = s_d * s_d
            w_bond = torch.sigmoid((sy - 1e-4) / 1e-4) * (s_sq / (s_sq + 1e-6))
            c_max = 0.15
            gamma2 = self.secant_gamma_bb * self.secant_gamma_bb
            sy_pos = 1e-4 * F.softplus(sy / 1e-4)
            c_sec = w_bond * c_max * torch.tanh(sy_pos / (c_max * (y_d * y_d + gamma2)))

            alpha_bfgs = -self.gamma_bond_bfgs.to(work_dt) * c_sec * f_par_2
            msg_bfgs = (alpha_bfgs * coord_norm_e * env_e).unsqueeze(-1) * r_hat_e
            du_bfgs = torch.zeros((num_nodes, 3), dtype=work_dt, device=s_ffn.device)
            du_bfgs.index_add_(0, r_e, msg_bfgs)
        return base_du + du_bfgs


class V40ForceConditionedTrustRegionXHead(ForceConditionedTrustRegionXHead):
    """Adds O(3) Node SPD Inverse Stiffness (`0e+2e`), Piezo/Kleinman (`(1o+3o)x(0e+2e)`), & Step-2 Powell BFGS."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        vec_channels: int = 96,
        max_disp_A: float = 0.50,
        enable_secant_memory: bool = False,
        sec_vec_channels: int = 32,
        enable_spd_metric_arch: bool = False,
        enable_powell_bfgs: bool = False,
        riem_hidden_dim: int = 48,
        piezo_channels: int = 16,
    ) -> None:
        super().__init__(
            hidden_irreps=hidden_irreps,
            scalar_dim=scalar_dim,
            cond_dim=cond_dim,
            vec_channels=vec_channels,
            max_disp_A=max_disp_A,
            enable_secant_memory=enable_secant_memory,
            sec_vec_channels=sec_vec_channels,
        )
        self.enable_spd_metric_arch = bool(enable_spd_metric_arch)
        self.enable_powell_bfgs = bool(enable_powell_bfgs)
        self.alpha_min = 0.005
        self.alpha_max = 0.250
        self.alpha_ref = 0.040
        self.rho_spd_max = 0.85

        _, b6, b2e, _ = _cached_orthonormal_elast_bases()
        if self.enable_spd_metric_arch or self.enable_powell_bfgs:
            self.register_buffer("sym_basis_6", b6.clone(), persistent=False)
            self.register_buffer("sym_basis_2e", b2e.clone(), persistent=False)

        if self.enable_spd_metric_arch:
            s2e, e2e, mul2e = _find_irrep_slice(self.hidden_irreps, "2e")
            if mul2e <= 0:
                raise ValueError(f"Expected '2e' in hidden_irreps={self.hidden_irreps}")
            self._slice_2e_start = s2e
            self._slice_2e_stop = e2e
            self.riem_c2e = mul2e + 1
            self.riem_hidden_dim = int(riem_hidden_dim)
            self.piezo_ch = int(piezo_channels)

            p0 = (self.alpha_ref - self.alpha_min) / (self.alpha_max - self.alpha_min)
            self._alpha_bias_init = math.log(p0 / (1.0 - p0))

            self.riem_x_mlp = nn.Sequential(
                nn.Linear(scalar_dim + cond_dim + 3, self.riem_hidden_dim),
                nn.LayerNorm(self.riem_hidden_dim),
                nn.SiLU(),
            )
            self.alpha_out = nn.Linear(self.riem_hidden_dim, 1)
            self.q2e_gate_out = nn.Linear(self.riem_hidden_dim, self.riem_c2e)
            self.q2e_lin_out = o3.Linear(o3.Irreps(f"{self.riem_c2e}x2e"), o3.Irreps("1x2e"))

            piezo_irreps = o3.Irreps(f"{self.piezo_ch}x1o + {self.piezo_ch}x3o")
            self.lin_piezo_node = o3.Linear(self.hidden_irreps, piezo_irreps)
            self.piezo_gate_out = nn.Linear(self.riem_hidden_dim, 2 * self.piezo_ch)
            self.tp_piezo = o3.FullyConnectedTensorProduct(
                piezo_irreps, o3.Irreps("1x0e + 1x2e"), o3.Irreps("1x1o")
            )
            self.reset_v40_zero_delta_init()

        if self.enable_powell_bfgs:
            self.gamma_x_bfgs = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_v40_zero_delta_init(self) -> None:
        if self.enable_spd_metric_arch:
            self.alpha_out.weight.zero_()
            self.alpha_out.bias.fill_(self._alpha_bias_init)
            self.q2e_gate_out.weight.zero_()
            self.q2e_gate_out.bias.zero_()
            self.q2e_lin_out.weight.zero_()
            self.piezo_gate_out.weight.zero_()
            self.piezo_gate_out.bias.zero_()
            self.tp_piezo.weight.zero_()
        if self.enable_powell_bfgs and hasattr(self, "gamma_x_bfgs"):
            self.gamma_x_bfgs.zero_()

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
        w_strain_detached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.enable_spd_metric_arch and not self.enable_powell_bfgs:
            return super().forward(
                s_ffn=s_ffn,
                node_irreps=node_irreps,
                cond_node=cond_node,
                pred_forces=pred_forces,
                force_gated_1o=force_gated_1o,
                stress_invariants_graph=stress_invariants_graph,
                batch=batch,
                num_graphs=num_graphs,
                delta_u_edge=delta_u_edge,
                delta_u_prev=delta_u_prev,
                forces_prev=forces_prev,
            )

        N = s_ffn.shape[0]
        if N == 0 or num_graphs == 0:
            return torch.zeros((N, 3), dtype=s_ffn.dtype, device=s_ffn.device)

        p_dtype = self.precond_gate[0].weight.dtype
        work_dt = torch.float64 if pred_forces.dtype == torch.float64 else torch.float32
        s_in = s_ffn.to(p_dtype)
        irr_in = node_irreps.to(p_dtype)
        c_in = cond_node.to(p_dtype)
        f_pred = pred_forces.to(p_dtype)
        f_feat = force_gated_1o.to(p_dtype)

        irr_norm = self.norm_irr(irr_in)
        disp_1o = self.lin_disp_in(irr_norm).view(N, self.vec_channels, 3)
        combined_1o = torch.cat([disp_1o, f_feat, f_pred.unsqueeze(1)], dim=1)

        f_mag = torch.sqrt(torch.sum(f_pred.to(work_dt) ** 2, dim=-1, keepdim=True) + 1e-12)
        log_f_mag = torch.log1p(f_mag).to(p_dtype)
        s_inv_node = stress_invariants_graph.to(p_dtype).index_select(0, batch)
        sc_x = torch.cat([s_in, c_in, log_f_mag, s_inv_node], dim=-1)

        gates = self.precond_gate(sc_x).unsqueeze(-1)
        gated_1o = (combined_1o * gates).reshape(N, self.total_vec_channels * 3)
        raw_u = self.lin_disp_out(gated_1o)

        delta_u_sec: Optional[torch.Tensor] = None
        if self.enable_secant_memory and delta_u_prev is not None and forces_prev is not None:
            du1_w = delta_u_prev.to(work_dt)
            f1_w = forces_prev.to(work_dt)
            f2_w = pred_forces.to(work_dt)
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
                [(du1_w / 0.05).to(p_dtype), df_21_w.to(p_dtype), f2_w.to(p_dtype), f1_w.to(p_dtype)],
                dim=1,
            )
            sec_vec_cat = torch.cat([sec_bb_1o, phys_sec_1o], dim=1)
            sec_gates = self.sec_gate_mlp(torch.cat([s_in, c_in, s_inv_node, sec_scalars], dim=-1)).unsqueeze(-1)
            sec_gated = (sec_vec_cat * sec_gates).reshape(N, self.total_sec_channels * 3)
            delta_u_sec = self.sec_disp_out(sec_gated)

        delta_u_spd: Optional[torch.Tensor] = None
        delta_u_piezo: Optional[torch.Tensor] = None
        m_inv_prior: Optional[torch.Tensor] = None

        if self.enable_spd_metric_arch:
            h_riem = self.riem_x_mlp(sc_x)
            alpha_i = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_out(h_riem))

            with torch.amp.autocast("cuda", enabled=False):
                fw = pred_forces.to(work_dt)
                b2e_w = self.sym_basis_2e.to(work_dt)
                f_denom = torch.sum(fw * fw, dim=-1, keepdim=True) + 0.01
                f_2e = torch.einsum("mij,ni,nj->nm", b2e_w, fw, fw) / f_denom

            node_2e = irr_norm[:, self._slice_2e_start : self._slice_2e_stop].view(N, self.riem_c2e - 1, 5)
            cat_2e = torch.cat([node_2e, f_2e.to(p_dtype).unsqueeze(1)], dim=1)
            g_2e = self.q2e_gate_out(h_riem).unsqueeze(-1)
            mod_2e = (cat_2e * (1.0 + g_2e)).reshape(N, self.riem_c2e * 5)
            q2e_5 = self.q2e_lin_out(mod_2e)

            with torch.amp.autocast("cuda", enabled=False):
                eye3 = torch.eye(3, dtype=work_dt, device=s_ffn.device).unsqueeze(0)
                q_tilde = torch.einsum("nm,mij->nij", q2e_5.to(work_dt), self.sym_basis_2e.to(work_dt))
                q_tilde = symmetrize_3x3(q_tilde)
                q_sq = torch.sum(q_tilde.reshape(N, 9) ** 2, dim=-1)
                scale_q = (
                    alpha_i.to(work_dt).squeeze(-1)
                    * math.sqrt(1.5)
                    * self.rho_spd_max
                    * _sinc_tanh_from_sq(q_sq)
                ).view(N, 1, 1)
                q_mat = scale_q * q_tilde
                m_inv_prior = alpha_i.to(work_dt).unsqueeze(-1) * eye3 + q_mat
                # Exact Step-0 zero residual: (M_i^{-1} - alpha_ref * I_3) @ F_i
                dm_inv = m_inv_prior - float(self.alpha_ref) * eye3
                delta_u_spd = torch.einsum("nij,nj->ni", dm_inv, pred_forces.to(work_dt))

            if w_strain_detached is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    ws_sym = symmetrize_3x3(w_strain_detached.to(work_dt))
                    c_eps_g = torch.einsum("cij,bij->bc", self.sym_basis_6.to(work_dt), ws_sym / 0.02).to(p_dtype)
                c_eps_n = c_eps_g.index_select(0, batch)
                raw_1o3o = self.lin_piezo_node(irr_norm)
                C_p = self.piezo_ch
                p_1o = raw_1o3o[:, : 3 * C_p].view(N, C_p, 3)
                p_3o = raw_1o3o[:, 3 * C_p :].view(N, C_p, 7)
                gp = self.piezo_gate_out(h_riem)
                mod_1o = (p_1o * (1.0 + gp[:, :C_p]).unsqueeze(-1)).reshape(N, 3 * C_p)
                mod_3o = (p_3o * (1.0 + gp[:, C_p:]).unsqueeze(-1)).reshape(N, 7 * C_p)
                delta_u_piezo = self.tp_piezo(torch.cat([mod_1o, mod_3o], dim=-1), c_eps_n)

        delta_u_bfgs: Optional[torch.Tensor] = None
        if self.enable_powell_bfgs and delta_u_prev is not None and forces_prev is not None:
            with torch.amp.autocast("cuda", enabled=False):
                eye3 = torch.eye(3, dtype=work_dt, device=s_ffn.device).unsqueeze(0)
                h0_x = m_inv_prior if m_inv_prior is not None else (float(self.alpha_ref) * eye3.expand(N, 3, 3))
                s_u = delta_u_prev.to(work_dt)
                f2_b = pred_forces.to(work_dt)
                y_u = -(f2_b - forces_prev.to(work_dt))
                h_sec = damped_spd_inverse_bfgs(h0_x, s_u, y_u, s_min=1e-3)
                delta_u_bfgs = self.gamma_x_bfgs.to(work_dt) * torch.einsum("nij,nj->ni", h_sec - h0_x, f2_b)

        with torch.amp.autocast("cuda", enabled=False):
            u_tot = raw_u.to(work_dt)
            if delta_u_edge is not None:
                u_tot = u_tot + delta_u_edge.to(work_dt)
            if delta_u_sec is not None:
                u_tot = u_tot + delta_u_sec.to(work_dt)
            if delta_u_spd is not None:
                u_tot = u_tot + delta_u_spd
            if delta_u_piezo is not None:
                u_tot = u_tot + delta_u_piezo.to(work_dt)
            if delta_u_bfgs is not None:
                u_tot = u_tot + delta_u_bfgs

            u_centered = project_zero_com(u_tot, batch=batch, num_graphs=num_graphs)
            u_sq = torch.sum(u_centered ** 2, dim=-1)
            max_sq_g = torch.zeros((num_graphs,), dtype=work_dt, device=u_sq.device)
            max_sq_g.scatter_reduce_(0, batch, u_sq, reduce="amax", include_self=True)

            m_g = torch.sqrt(max_sq_g + 1e-12)
            r_max = self.max_disp_A
            eta_g = (r_max / m_g) * torch.tanh(m_g / r_max)
            w_cart = u_centered * eta_g.index_select(0, batch).unsqueeze(-1)
        return w_cart.to(p_dtype)


class V40StressConditionedTrustRegionStrainHead(StressConditionedTrustRegionStrainHead):
    """Adds O(3) `6x6` Voigt SPD Compliance (`2x0e + 2x2e + 1x4e -> Sym^+(6)`) & Step-2 Powell BFGS."""

    def __init__(
        self,
        hidden_irreps: Union[str, o3.Irreps] = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        scalar_dim: int = 256,
        cond_dim: int = 256,
        strain_channels: int = 64,
        max_strain: float = 0.10,
        enable_secant_memory: bool = False,
        sec_strain_channels: int = 16,
        enable_spd_metric_arch: bool = False,
        enable_powell_bfgs: bool = False,
        voigt_hidden_dim: int = 48,
        voigt_c02: int = 24,
        voigt_c4: int = 16,
    ) -> None:
        super().__init__(
            scalar_dim=scalar_dim,
            cond_dim=cond_dim,
            strain_channels=strain_channels,
            max_strain=max_strain,
            enable_secant_memory=enable_secant_memory,
            sec_strain_channels=sec_strain_channels,
        )
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.enable_spd_metric_arch = bool(enable_spd_metric_arch)
        self.enable_powell_bfgs = bool(enable_powell_bfgs)
        self.s_ref_gpa_inv = 0.005
        self.r_voigt_max = 2.5

        elast_irreps, b6, _, v21 = _cached_orthonormal_elast_bases()
        self.register_buffer("sym_basis_exact64", b6.clone(), persistent=False)
        if self.enable_spd_metric_arch:
            s4e, e4e, mul4e = _find_irrep_slice(self.hidden_irreps, "4e")
            if mul4e <= 0:
                raise ValueError(f"Expected '4e' in hidden_irreps={self.hidden_irreps}")
            self._slice_4e_start = s4e
            self._slice_4e_stop = e4e
            self.voigt_c02 = min(int(voigt_c02), self.strain_channels)
            self.voigt_c4 = int(voigt_c4)
            self.voigt_hidden_dim = int(voigt_hidden_dim)

            self.register_buffer("voigt_sym6_basis", v21.clone(), persistent=False)
            irr_4e_in = o3.Irreps(f"{mul4e}x4e")
            irr_4e_mid = o3.Irreps(f"{self.voigt_c4}x4e")
            self.norm_4e = RMSLayerNorm(irreps=irr_4e_in, centering=False, std_balance_degrees=True)
            self.lin_4e_in = o3.Linear(irr_4e_in, irr_4e_mid)

            n_gates = 3 * self.voigt_c02 + self.voigt_c4
            self.voigt_ctx_mlp = nn.Sequential(
                nn.Linear(scalar_dim + cond_dim + 3, self.voigt_hidden_dim),
                nn.LayerNorm(self.voigt_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.voigt_hidden_dim, n_gates),
            )
            in_voigt_irr = o3.Irreps(f"{self.voigt_c02}x0e + {self.voigt_c02}x2e + {self.voigt_c4}x4e")
            self.lin_compliance_voigt = o3.Linear(in_voigt_irr, elast_irreps)
            self.lin_s_quad = o3.Linear(elast_irreps, elast_irreps)
            self.reset_v40_zero_delta_init()

        if self.enable_powell_bfgs:
            self.gamma_eps_bfgs = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_v40_zero_delta_init(self) -> None:
        if self.enable_spd_metric_arch:
            self.voigt_ctx_mlp[-1].weight.zero_()
            self.voigt_ctx_mlp[-1].bias.zero_()
            self.lin_compliance_voigt.weight.zero_()
            self.lin_s_quad.weight.zero_()
        if self.enable_powell_bfgs and hasattr(self, "gamma_eps_bfgs"):
            self.gamma_eps_bfgs.zero_()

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
        node_irreps: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.enable_spd_metric_arch and not self.enable_powell_bfgs:
            return super().forward(
                pooled_s=pooled_s,
                cond_graph=cond_graph,
                pooled_0e2e=pooled_0e2e,
                stress_coeff_6=stress_coeff_6,
                stress_invariants_graph=stress_invariants_graph,
                fmax_pred_graph=fmax_pred_graph,
                delta_eps_prev=delta_eps_prev,
                stress_prev=stress_prev,
            )

        B = pooled_s.shape[0]
        if B == 0:
            return torch.zeros((0, 3, 3), dtype=pooled_s.dtype, device=pooled_s.device)

        p_dtype = self.ctx_mlp[0].weight.dtype
        work_dt = torch.float64 if stress_coeff_6.dtype == torch.float64 else torch.float32
        C = self.strain_channels
        TC = self.total_channels

        p_0e = pooled_0e2e[:, :C].to(p_dtype)
        p_2e = pooled_0e2e[:, C:].view(B, C, 5).to(p_dtype)

        s_coeff_gpa_w = stress_coeff_6.to(work_dt) * EV_PER_A3_TO_GPA
        s_coeff_gpa = s_coeff_gpa_w.to(p_dtype)
        cat_0e = torch.cat([p_0e, s_coeff_gpa[:, :1]], dim=-1)
        cat_2e = torch.cat([p_2e, s_coeff_gpa[:, 1:].view(B, 1, 5)], dim=1)

        log_fmax = torch.log1p(fmax_pred_graph.to(work_dt)).unsqueeze(-1).to(p_dtype)
        b_sym_active = self.sym_basis_exact64 if work_dt == torch.float64 else self.sym_basis.to(work_dt)
        sc_in = torch.cat(
            [pooled_s.to(p_dtype), cond_graph.to(p_dtype), stress_invariants_graph.to(p_dtype), log_fmax],
            dim=-1,
        )
        ctx = self.ctx_mlp(sc_in)
        g_0e, b_0e, g_2e = ctx[:, :TC], ctx[:, TC : 2 * TC], ctx[:, 2 * TC :]

        mod_0e = cat_0e * (1.0 + g_0e) + b_0e
        mod_2e = (cat_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(B, TC * 5)
        raw_coeff_6 = self.lin_strain_out(torch.cat([mod_0e, mod_2e], dim=-1))

        if self.enable_secant_memory and delta_eps_prev is not None and stress_prev is not None:
            with torch.amp.autocast("cuda", enabled=False):
                b_sym = b_sym_active
                deps1 = symmetrize_3x3(delta_eps_prev.to(work_dt))
                s1_gpa = symmetrize_3x3(stress_prev.to(work_dt)) * EV_PER_A3_TO_GPA
                s2_gpa = symmetrize_3x3(torch.einsum("bc,cij->bij", s_coeff_gpa_w, b_sym))
                ds_21_gpa = s2_gpa - s1_gpa

                c_deps1 = torch.einsum("cij,bij->bc", b_sym, deps1 / 0.02).to(p_dtype)
                c_ds21 = torch.einsum("cij,bij->bc", b_sym, ds_21_gpa).to(p_dtype)
                c_s1 = torch.einsum("cij,bij->bc", b_sym, s1_gpa).to(p_dtype)

                dot_s2_s1 = torch.asinh(torch.sum((s2_gpa * s1_gpa).reshape(B, -1), dim=-1))
                curv_s = torch.asinh(torch.sum(((-ds_21_gpa) * deps1).reshape(B, -1), dim=-1) / 0.05)
                deps1_frob = torch.sqrt(torch.sum((deps1 * deps1).reshape(B, -1), dim=-1) + 1e-12)
                ds21_frob = torch.sqrt(torch.sum((ds_21_gpa * ds_21_gpa).reshape(B, -1), dim=-1) + 1e-12)
                sec_s_inv = torch.stack(
                    [dot_s2_s1, curv_s, torch.log1p(deps1_frob / 0.01), torch.log1p(ds21_frob / 0.50)],
                    dim=-1,
                ).to(p_dtype)

            CS = self.sec_strain_channels
            TSC = self.total_sec_channels
            sec_0e = torch.cat([p_0e[:, :CS], c_deps1[:, :1], c_ds21[:, :1], s_coeff_gpa[:, :1], c_s1[:, :1]], dim=-1)
            sec_2e = torch.cat(
                [p_2e[:, :CS, :], c_deps1[:, 1:].view(B, 1, 5), c_ds21[:, 1:].view(B, 1, 5), s_coeff_gpa[:, 1:].view(B, 1, 5), c_s1[:, 1:].view(B, 1, 5)],
                dim=1,
            )
            sec_ctx = self.sec_ctx_mlp(torch.cat([sc_in, sec_s_inv], dim=-1))
            sg_0e, sb_0e, sg_2e = sec_ctx[:, :TSC], sec_ctx[:, TSC : 2 * TSC], sec_ctx[:, 2 * TSC :]
            smod_0e = sec_0e * (1.0 + sg_0e) + sb_0e
            smod_2e = (sec_2e * (1.0 + sg_2e).unsqueeze(-1)).reshape(B, TSC * 5)
            raw_coeff_6 = raw_coeff_6 + self.sec_strain_out(torch.cat([smod_0e, smod_2e], dim=-1))

        s6_prior: Optional[torch.Tensor] = None
        dc_voigt: Optional[torch.Tensor] = None
        if self.enable_spd_metric_arch:
            C02 = self.voigt_c02
            C4 = self.voigt_c4
            if node_irreps is not None and batch is not None and node_irreps.shape[0] > 0:
                irr_4e = node_irreps[:, self._slice_4e_start : self._slice_4e_stop].to(p_dtype)
                mid_4e = self.lin_4e_in(self.norm_4e(irr_4e))
                p_4e = scatter_mean_atoms(mid_4e, batch=batch, num_graphs=B).view(B, C4, 9)
            else:
                p_4e = torch.zeros((B, C4, 9), dtype=p_dtype, device=pooled_s.device)

            with torch.amp.autocast("cuda", enabled=False):
                s_norm_sq = torch.sum(s_coeff_gpa_w * s_coeff_gpa_w, dim=-1, keepdim=True)
                s_hat_6 = s_coeff_gpa_w * torch.rsqrt(s_norm_sq + 4.0)
                s_quad_21 = torch.einsum(
                    "uab,ga,gb->gu", self.voigt_sym6_basis.to(work_dt), s_hat_6, s_hat_6
                ).to(p_dtype)

            vctx = self.voigt_ctx_mlp(sc_in)
            vg0 = vctx[:, :C02]
            vb0 = vctx[:, C02 : 2 * C02]
            vg2 = vctx[:, 2 * C02 : 3 * C02]
            vg4 = vctx[:, 3 * C02 :]

            v_0e = p_0e[:, :C02] * (1.0 + vg0) + vb0
            v_2e = (p_2e[:, :C02, :] * (1.0 + vg2).unsqueeze(-1)).reshape(B, C02 * 5)
            v_4e = (p_4e * (1.0 + vg4).unsqueeze(-1)).reshape(B, C4 * 9)
            v_21 = self.lin_compliance_voigt(torch.cat([v_0e, v_2e, v_4e], dim=-1)) + self.lin_s_quad(s_quad_21)

            with torch.amp.autocast("cuda", enabled=False):
                eye6 = torch.eye(6, dtype=work_dt, device=pooled_s.device).unsqueeze(0)
                a_sym6 = torch.einsum("gu,uab->gab", v_21.to(work_dt), self.voigt_sym6_basis.to(work_dt))
                a_sym6 = 0.5 * (a_sym6 + a_sym6.transpose(-1, -2))
                a_sq = torch.sum(a_sym6.reshape(B, 36) ** 2, dim=-1) / (self.r_voigt_max * self.r_voigt_max)
                a_hat = a_sym6 * _sinc_tanh_from_sq(a_sq).view(B, 1, 1)
                exp_a = torch.linalg.matrix_exp(a_hat)
                s6_prior = float(self.s_ref_gpa_inv) * (0.5 * (exp_a + exp_a.transpose(-1, -2)))
                # Tensile-positive stress convention: downhill step = -S_b @ s_gpa
                dc_voigt = -torch.einsum("gab,gb->ga", s6_prior - float(self.s_ref_gpa_inv) * eye6, s_coeff_gpa_w)

        dc_bfgs: Optional[torch.Tensor] = None
        if self.enable_powell_bfgs and delta_eps_prev is not None and stress_prev is not None:
            with torch.amp.autocast("cuda", enabled=False):
                eye6 = torch.eye(6, dtype=work_dt, device=pooled_s.device).unsqueeze(0)
                b_sym = b_sym_active
                deps1_w = symmetrize_3x3(delta_eps_prev.to(work_dt))
                s1_gpa_w = symmetrize_3x3(stress_prev.to(work_dt)) * EV_PER_A3_TO_GPA
                c_s1_w = torch.einsum("cij,bij->bc", b_sym, s1_gpa_w)
                s_eps_6 = torch.einsum("cij,bij->bc", b_sym, deps1_w)
                # Stress = +(1/V) dE/d(eps), so y_eps = +Delta sigma_GPa!
                y_eps_6 = s_coeff_gpa_w - c_s1_w
                s0_6 = s6_prior if s6_prior is not None else (float(self.s_ref_gpa_inv) * eye6.expand(B, 6, 6))
                s_sec_6 = damped_spd_inverse_bfgs(s0_6, s_eps_6, y_eps_6, s_min=2e-4)
                dc_bfgs = -self.gamma_eps_bfgs.to(work_dt) * torch.einsum(
                    "gab,gb->ga", s_sec_6 - s0_6, s_coeff_gpa_w
                )

        with torch.amp.autocast("cuda", enabled=False):
            tot_coeff_6 = raw_coeff_6.to(work_dt)
            if dc_voigt is not None:
                tot_coeff_6 = tot_coeff_6 + dc_voigt
            if dc_bfgs is not None:
                tot_coeff_6 = tot_coeff_6 + dc_bfgs

            raw_strain = torch.einsum("bc,cij->bij", tot_coeff_6, b_sym_active)
            raw_strain = 0.5 * (raw_strain + raw_strain.transpose(-1, -2))
            frob = torch.sqrt(torch.sum(raw_strain.reshape(B, -1) ** 2, dim=-1) + 1e-12)
            s_max = self.max_strain
            scale_b = ((s_max / frob) * torch.tanh(frob / s_max)).view(B, 1, 1)
            out_strain = raw_strain * scale_b
        return out_strain.to(p_dtype)


class V40RiemannianMicroRefinerModel(V30MicroRefinerModel):
    """Isolated Stage-2 `V4.0-RiemannianMicro` Student (`0` Teacher FIRE Steps)."""

    _V40_KEY_SUBSTRINGS: Tuple[str, ...] = (
        "warp_coeff_buf",
        "edge_spring_head.gamma_bond_bfgs",
        "micro_x_head.riem_x_mlp.",
        "micro_x_head.alpha_out.",
        "micro_x_head.q2e_gate_out.",
        "micro_x_head.q2e_lin_out.",
        "micro_x_head.lin_piezo_node.",
        "micro_x_head.piezo_gate_out.",
        "micro_x_head.tp_piezo.",
        "micro_x_head.gamma_x_bfgs",
        "micro_strain_head.norm_4e.",
        "micro_strain_head.lin_4e_in.",
        "micro_strain_head.voigt_ctx_mlp.",
        "micro_strain_head.lin_compliance_voigt.",
        "micro_strain_head.lin_s_quad.",
        "micro_strain_head.gamma_eps_bfgs",
    )

    @classmethod
    def is_v40_riemannian_param_key(cls, key: str) -> bool:
        return any(sub in key for sub in cls._V40_KEY_SUBSTRINGS)

    def __init__(
        self,
        *args: Any,
        enable_spd_metric_arch: bool = False,
        enable_powell_bfgs: bool = False,
        enable_warped_pullback: bool = False,
        init_warp_coeff: float = 0.0,
        riem_hidden_dim: int = 48,
        piezo_channels: int = 16,
        voigt_hidden_dim: int = 48,
        voigt_c02: int = 24,
        voigt_c4: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_spd_metric_arch = bool(enable_spd_metric_arch)
        self.enable_powell_bfgs = bool(enable_powell_bfgs)
        self.enable_warped_pullback = bool(enable_warped_pullback)
        self.riem_hidden_dim = int(riem_hidden_dim)
        self.piezo_channels = int(piezo_channels)
        self.voigt_hidden_dim = int(voigt_hidden_dim)
        self.voigt_c02 = int(voigt_c02)
        self.voigt_c4 = int(voigt_c4)

        if self.enable_warped_pullback:
            self.register_buffer(
                "warp_coeff_buf",
                torch.tensor([float(init_warp_coeff)], dtype=torch.float32),
                persistent=True,
            )

        vec_ch = self.hidden_irreps.count("1o") if self.hidden_irreps.count("1o") > 0 else 96
        str_ch = self.hidden_irreps.count("2e") if self.hidden_irreps.count("2e") > 0 else 64

        if self.enable_edge_spring and self.enable_powell_bfgs:
            self.edge_spring_head = V40PairwiseEdgeSpringHead(
                scalar_dim=self.scalar_dim,
                cond_dim=self.cond_dim,
                hidden_dim=self.edge_spring_hidden_dim,
                cutoff=self.edge_spring_cutoff,
                polynomial_p=self.radial_polynomial_p,
                enable_secant_memory=self.enable_secant_memory,
                enable_powell_bfgs=self.enable_powell_bfgs,
            )

        if self.enable_spd_metric_arch or self.enable_powell_bfgs:
            self.micro_x_head = V40ForceConditionedTrustRegionXHead(
                hidden_irreps=self.hidden_irreps,
                scalar_dim=self.scalar_dim,
                cond_dim=self.cond_dim,
                vec_channels=vec_ch,
                max_disp_A=self.max_disp_A,
                enable_secant_memory=self.enable_secant_memory,
                sec_vec_channels=min(32, vec_ch),
                enable_spd_metric_arch=self.enable_spd_metric_arch,
                enable_powell_bfgs=self.enable_powell_bfgs,
                riem_hidden_dim=self.riem_hidden_dim,
                piezo_channels=self.piezo_channels,
            )
            self.micro_strain_head = V40StressConditionedTrustRegionStrainHead(
                hidden_irreps=self.hidden_irreps,
                scalar_dim=self.scalar_dim,
                cond_dim=self.cond_dim,
                strain_channels=str_ch,
                max_strain=self.max_strain,
                enable_secant_memory=self.enable_secant_memory,
                sec_strain_channels=min(16, str_ch),
                enable_spd_metric_arch=self.enable_spd_metric_arch,
                enable_powell_bfgs=self.enable_powell_bfgs,
                voigt_hidden_dim=self.voigt_hidden_dim,
                voigt_c02=self.voigt_c02,
                voigt_c4=self.voigt_c4,
            )

    def current_warp_coeff(self) -> float:
        if self.enable_warped_pullback and hasattr(self, "warp_coeff_buf"):
            return float(self.warp_coeff_buf.item())
        return 0.0

    @torch.no_grad()
    def set_warp_coeff(self, val: float) -> None:
        if self.enable_warped_pullback and hasattr(self, "warp_coeff_buf"):
            self.warp_coeff_buf.fill_(float(val))

    @torch.no_grad()
    def reset_v40_heads_zero_delta_(self) -> None:
        if isinstance(self.micro_x_head, V40ForceConditionedTrustRegionXHead):
            self.micro_x_head.reset_v40_zero_delta_init()
        if isinstance(self.micro_strain_head, V40StressConditionedTrustRegionStrainHead):
            self.micro_strain_head.reset_v40_zero_delta_init()
        if isinstance(self.edge_spring_head, V40PairwiseEdgeSpringHead) and self.edge_spring_head.enable_powell_bfgs:
            self.edge_spring_head.gamma_bond_bfgs.zero_()

    @classmethod
    def from_pretrained_prophet_v40(
        cls,
        ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        n_layers: int = 6,
        cond_dim: int = 256,
        max_disp_A: float = 0.50,
        max_strain: float = 0.10,
        enable_edge_spring: bool = True,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_secant_memory: bool = True,
        enable_spd_metric_arch: bool = False,
        enable_powell_bfgs: bool = False,
        enable_warped_pullback: bool = False,
        init_warp_coeff: float = 0.0,
        riem_hidden_dim: int = 48,
        piezo_channels: int = 16,
        voigt_hidden_dim: int = 48,
        voigt_c02: int = 24,
        voigt_c4: int = 16,
        use_kernel: Optional[bool] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "V40RiemannianMicroRefinerModel":
        ckpt_p = Path(ckpt_path)
        if ckpt_p.is_file():
            with open(ckpt_p, "rb") as f:
                cfg = json.loads(f.readline().decode())
            atomic_nums = [int(z) for z in cfg["atomic_numbers"]]
            atom_energies = [float(cfg["atom_energies"][str(z)]) for z in atomic_nums]
        else:
            cfg = {
                "lmax": 4,
                "hidden_irreps": "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
                "cutoffs": [3.0, 7.0],
                "radial_basis_size": 64,
                "radial_mlp_size": 64,
                "radial_mlp_layers": 2,
                "radial_polynomial_p": 6.0,
                "mlp_init_scale": 4.0,
                "index_weights": False,
                "layer_norm": True,
                "shift": -4.3250839528546265,
                "scale": 0.8080419656942678,
                "avg_n_neighbors": 39.200198903821516,
                "model_name": "prophet-06",
            }
            atomic_nums = list(range(1, 90))
            atom_energies = [0.0] * len(atomic_nums)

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
            n_layers=int(n_layers),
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
            cond_dim=int(cond_dim),
            max_disp_A=float(max_disp_A),
            max_strain=float(max_strain),
            enable_edge_spring=bool(enable_edge_spring),
            edge_spring_cutoff=float(edge_spring_cutoff),
            edge_spring_hidden_dim=int(edge_spring_hidden_dim),
            enable_secant_memory=bool(enable_secant_memory),
            enable_spd_metric_arch=bool(enable_spd_metric_arch),
            enable_powell_bfgs=bool(enable_powell_bfgs),
            enable_warped_pullback=bool(enable_warped_pullback),
            init_warp_coeff=float(init_warp_coeff),
            riem_hidden_dim=int(riem_hidden_dim),
            piezo_channels=int(piezo_channels),
            voigt_hidden_dim=int(voigt_hidden_dim),
            voigt_c02=int(voigt_c02),
            voigt_c4=int(voigt_c4),
        )
        if ckpt_p.is_file():
            model.load_pretrained_prophet_weights(ckpt_p)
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
        """Single pure-student micro-refinement pass (`w_strain` computed BEFORE `w_cart` for Piezo & Warped Pullback)."""
        if not (self.enable_spd_metric_arch or self.enable_powell_bfgs or self.enable_warped_pullback):
            return super().forward(
                species=species,
                frac_coords=frac_coords,
                cell=cell,
                batch=batch,
                lam=lam,
                return_hidden=return_hidden,
                edge_index=edge_index,
                edge_shifts=edge_shifts,
                secant_state=secant_state,
            )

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

        cond_graph = self.completion_embedder(lam_tensor)
        cond_node = cond_graph.index_select(0, batch)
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

            stress_gpa = pred_stress.to(step_dt) * EV_PER_A3_TO_GPA
            frob_s_gpa = torch.sqrt(torch.sum(stress_gpa.reshape(-1, 9) ** 2, dim=-1) + 1e-12)
            tr_s_gpa = torch.diagonal(stress_gpa, dim1=-2, dim2=-1).sum(dim=-1) / 3.0
            stress_invariants_graph = torch.stack([torch.log1p(frob_s_gpa), tr_s_gpa], dim=-1)

            f_atom_mag = torch.sqrt(torch.sum(pred_forces.to(step_dt) ** 2, dim=-1) + 1e-12)
            fmax_pred_graph = torch.zeros((B,), dtype=step_dt, device=cell.device)
            if N > 0 and B > 0:
                fmax_pred_graph.scatter_reduce_(0, batch, f_atom_mag, reduce="amax", include_self=True)

            # Compute cell strain FIRST so detached `w_strain` feeds Piezo/Kleinman & Warped Semi-Direct Pullback
            if isinstance(self.micro_strain_head, V40StressConditionedTrustRegionStrainHead):
                w_strain = self.micro_strain_head(
                    pooled_s=pooled_s,
                    cond_graph=cond_graph,
                    pooled_0e2e=pooled_0e2e,
                    stress_coeff_6=stress_coeff_6,
                    stress_invariants_graph=stress_invariants_graph,
                    fmax_pred_graph=fmax_pred_graph,
                    delta_eps_prev=delta_eps_prev,
                    stress_prev=stress_prev,
                    node_irreps=node_irreps,
                    batch=batch,
                ).to(step_dt)
            else:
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

            if isinstance(self.micro_x_head, V40ForceConditionedTrustRegionXHead):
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
                    w_strain_detached=w_strain.detach(),
                ).to(step_dt)
            else:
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

            aux_e = self.aux_energy_head(
                node_scalars=node_scalars,
                species=species,
                batch=batch,
                num_graphs=B,
            ).to(step_dt)

            frac_in_step = frac_coords.to(step_dt)
            cell_in_step = cell.to(step_dt)
            lam_step = lam_tensor.to(step_dt)

            if self.enable_warped_pullback:
                frac_next_unwrap = step_fractional_coords_warped(
                    frac_coords=frac_in_step,
                    w_cart=w_cart,
                    cell=cell_in_step,
                    w_strain=w_strain,
                    lam=lam_step,
                    warp_coeff=self.current_warp_coeff(),
                    detach_strain_in_pullback=True,
                    batch=batch,
                    num_graphs=B,
                    wrap=False,
                )
            else:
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


def load_v40_compact_blocklora_any_model(
    model: nn.Module,
    state_dict: Mapping[str, Any],
    max_unique_params: int = 14_000_000,
    allow_missing_v40_heads: bool = False,
) -> int:
    """Loads compact BlockLoRA state_dict into `V40RiemannianMicroRefinerModel` (`allow_missing_v40_heads=True` ONLY at Step-0 warm-start)."""
    cleaned = _clean_checkpoint_sd(state_dict)
    n_floats = verify_compact_blocklora_checkpoint_dict(cleaned, max_micro_unique_params=int(max_unique_params))
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    bad_missing = [
        k
        for k in missing
        if ".tp." not in k
        and k not in ("species_cov_radii", "z_to_species_lut")
        and not (allow_missing_v40_heads and V40RiemannianMicroRefinerModel.is_v40_riemannian_param_key(k))
    ]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Compact V4.0 BlockLoRA load mismatch on {type(model).__name__}: "
            f"missing={bad_missing}, unexpected={unexpected}"
        )
    if allow_missing_v40_heads and isinstance(model, V40RiemannianMicroRefinerModel):
        has_src_v40 = any(V40RiemannianMicroRefinerModel.is_v40_riemannian_param_key(k) for k in cleaned)
        if not has_src_v40:
            model.reset_v40_heads_zero_delta_()
    return n_floats


def build_v40_duallora_micro_model(
    base_trunk_tensors: Mapping[str, torch.Tensor],
    o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
    macro_model: Any,
    prophet_ckpt_path: Union[str, Path],
    micro_rank_cfg: Any,
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    allow_missing_v40_heads: bool = False,
    n_layers: int = 6,
    cond_dim: int = 256,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    enable_spd_metric_arch: bool = False,
    enable_powell_bfgs: bool = False,
    enable_warped_pullback: bool = False,
    init_warp_coeff: float = 0.0,
    riem_hidden_dim: int = 48,
    piezo_channels: int = 16,
    voigt_hidden_dim: int = 48,
    voigt_c02: int = 24,
    voigt_c4: int = 16,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_cascade_params: int = 62_440_000,
) -> Tuple[V40RiemannianMicroRefinerModel, Dict[str, Any]]:
    """Builds `V4.0` on `V3.6-DualLoRA` (`240/240` `data_ptr()` matches, `< 62.44M` Teacher)."""
    from prophet_flow.models.v36_duallora_cascade import (
        count_v36_duallora_unique_parameters,
        parameterize_model_with_shared_trunk,
        rebind_blocklora_base_dict,
    )

    first_t = next(iter(base_trunk_tensors.values()))
    eff_dev = first_t.device if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and eff_dev.type == "cuda" and torch.cuda.is_available())

    micro_model = V40RiemannianMicroRefinerModel.from_pretrained_prophet_v40(
        ckpt_path=str(prophet_ckpt_path),
        n_layers=int(n_layers),
        cond_dim=int(cond_dim),
        max_disp_A=float(max_disp_A),
        max_strain=float(max_strain),
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_secant_memory=bool(enable_secant_memory),
        enable_spd_metric_arch=bool(enable_spd_metric_arch),
        enable_powell_bfgs=bool(enable_powell_bfgs),
        enable_warped_pullback=bool(enable_warped_pullback),
        init_warp_coeff=float(init_warp_coeff),
        riem_hidden_dim=int(riem_hidden_dim),
        piezo_channels=int(piezo_channels),
        voigt_hidden_dim=int(voigt_hidden_dim),
        voigt_c02=int(voigt_c02),
        voigt_c4=int(voigt_c4),
        use_kernel=eff_kernel,
        device=eff_dev,
    )
    parameterize_model_with_shared_trunk(
        target_model=micro_model,
        base_trunk_tensors=base_trunk_tensors,
        o3_specs=o3_specs,
        rank_cfg=micro_rank_cfg,
        dense_init_sd=None,
        compute_svd_delta_from_dense=False,
        zero_init_gain=1.0,
        allow_missing_v33_heads=False,
    )
    if compact_init_sd is not None:
        load_v40_compact_blocklora_any_model(
            micro_model,
            compact_init_sd,
            max_unique_params=14_000_000,
            allow_missing_v40_heads=bool(allow_missing_v40_heads),
        )
        rebind_blocklora_base_dict(micro_model, base_trunk_tensors)
        if allow_missing_v40_heads and micro_model.enable_warped_pullback:
            has_w = "warp_coeff_buf" in _clean_checkpoint_sd(compact_init_sd)
            if not has_w:
                micro_model.set_warp_coeff(float(init_warp_coeff))

    summary = count_v36_duallora_unique_parameters(
        base_trunk_tensors=base_trunk_tensors,
        macro_model=macro_model,
        micro_model=micro_model,
    )
    if int(summary["micro_shared_ptr_matches"]) != int(summary["n_shared_trunk_tensors"]):
        raise RuntimeError(
            f"V4.0 Micro shared pointer mismatch: {summary['micro_shared_ptr_matches']} / {summary['n_shared_trunk_tensors']}"
        )
    if int(summary["total_unique_cascade_params"]) >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V4.0 Total Cascade params ({summary['total_unique_cascade_params']:,}) >= Teacher ({max_total_cascade_params:,})!"
        )
    return micro_model, summary


def build_v40_asvd_micro_model(
    macro_model: Any,
    micro_rank_cfg: Any,
    prophet_ckpt_path: Union[str, Path],
    compact_init_sd: Optional[Mapping[str, torch.Tensor]] = None,
    allow_missing_v40_heads: bool = False,
    n_layers: int = 6,
    cond_dim: int = 256,
    max_disp_A: float = 0.50,
    max_strain: float = 0.10,
    enable_edge_spring: bool = True,
    edge_spring_cutoff: float = 4.5,
    edge_spring_hidden_dim: int = 128,
    enable_secant_memory: bool = True,
    enable_spd_metric_arch: bool = False,
    enable_powell_bfgs: bool = False,
    enable_warped_pullback: bool = False,
    init_warp_coeff: float = 0.0,
    riem_hidden_dim: int = 48,
    piezo_channels: int = 16,
    voigt_hidden_dim: int = 48,
    voigt_c02: int = 24,
    voigt_c4: int = 16,
    asvd_damp: float = 1e-4,
    zero_init_gain: float = 1.0,
    use_kernel: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    max_total_cascade_params: int = 31_220_000,
) -> Tuple[V40RiemannianMicroRefinerModel, Dict[str, Any], Dict[str, Any]]:
    """Builds `V4.0` on `< 0.5x` Teacher `V3.8/V3.9 Hybrid-ASVD` (`162/162` `data_ptr()` matches, `< 31.22M`!)."""
    import torch.nn.utils.parametrize as parametrize
    from prophet_flow.models.v35_blocklora_micro import select_2d_lora_rank
    from prophet_flow.models.v36_duallora_cascade import SharedBlock1DLoRAIso, SharedMatrixLoRAIso
    from prophet_flow.models.v38_hybrid_asvd_cascade import (
        SharedFactoredMatrixLoRA,
        count_v38_hybrid_asvd_unique_parameters,
        extract_v38_shared_trunk_refs,
        rebind_v38_micro_to_macro_refs,
    )

    eff_dev = next(macro_model.parameters()).device if device is None else torch.device(device)
    eff_kernel = bool(use_kernel and eff_dev.type == "cuda" and torch.cuda.is_available())
    macro_model.eval()
    macro_model.requires_grad_(False)
    shared_refs, o3_specs = extract_v38_shared_trunk_refs(macro_model)

    micro_model = V40RiemannianMicroRefinerModel.from_pretrained_prophet_v40(
        ckpt_path=str(prophet_ckpt_path),
        n_layers=int(n_layers),
        cond_dim=int(cond_dim),
        max_disp_A=float(max_disp_A),
        max_strain=float(max_strain),
        enable_edge_spring=bool(enable_edge_spring),
        edge_spring_cutoff=float(edge_spring_cutoff),
        edge_spring_hidden_dim=int(edge_spring_hidden_dim),
        enable_secant_memory=bool(enable_secant_memory),
        enable_spd_metric_arch=bool(enable_spd_metric_arch),
        enable_powell_bfgs=bool(enable_powell_bfgs),
        enable_warped_pullback=bool(enable_warped_pullback),
        init_warp_coeff=float(init_warp_coeff),
        riem_hidden_dim=int(riem_hidden_dim),
        piezo_channels=int(piezo_channels),
        voigt_hidden_dim=int(voigt_hidden_dim),
        voigt_c02=int(voigt_c02),
        voigt_c4=int(voigt_c4),
        use_kernel=eff_kernel,
        device=eff_dev,
    )

    for pname in sorted(shared_refs.keys()):
        mode, payload = shared_refs[pname]
        mod_path, attr = pname.rsplit(".", 1)
        mod = micro_model.get_submodule(mod_path)
        w_cur = getattr(mod, attr).detach()

        if mode == "dense":
            w_base = payload
            if pname in o3_specs:
                lora_mod: nn.Module = SharedBlock1DLoRAIso(
                    w_base_flat=w_base,
                    blocks=o3_specs[pname],
                    rank=int(micro_rank_cfg.r_o3),
                    dw_init_flat=None,
                    zero_init_gain=float(zero_init_gain),
                )
            else:
                r_2d = select_2d_lora_rank(pname, (int(w_base.shape[0]), int(w_base.shape[1])), micro_rank_cfg)
                if r_2d is None:
                    raise RuntimeError(f"Missing 2D Micro-LoRA rank for '{pname}'")
                lora_mod = SharedMatrixLoRAIso(
                    w_base_tensor=w_base,
                    rank=int(r_2d),
                    dw_init=None,
                    zero_init_gain=float(zero_init_gain),
                )
        else:
            u_base, v_base = payload
            r_2d = select_2d_lora_rank(pname, (int(u_base.shape[0]), int(v_base.shape[1])), micro_rank_cfg)
            if r_2d is None:
                raise RuntimeError(f"Missing 2D Micro-LoRA rank for factored '{pname}'")
            lora_mod = SharedFactoredMatrixLoRA(
                u_base_tensor=u_base,
                v_base_tensor=v_base,
                rank=int(r_2d),
                dw_init=None,
                xtx_cov=None,
                transposed_input=pname.endswith(".weight"),
                damp_rel=float(asvd_damp),
                zero_init_gain=float(zero_init_gain),
            )

        mod._parameters[attr] = nn.Parameter(
            torch.empty((0,), dtype=w_cur.dtype, device=w_cur.device),
            requires_grad=False,
        )
        parametrize.register_parametrization(mod, attr, lora_mod, unsafe=True)

    if compact_init_sd is not None:
        load_v40_compact_blocklora_any_model(
            micro_model,
            compact_init_sd,
            max_unique_params=10_000_000,
            allow_missing_v40_heads=bool(allow_missing_v40_heads),
        )
        rebind_v38_micro_to_macro_refs(micro_model, shared_refs)
        if allow_missing_v40_heads and micro_model.enable_warped_pullback:
            has_w = "warp_coeff_buf" in _clean_checkpoint_sd(compact_init_sd)
            if not has_w:
                micro_model.set_warp_coeff(float(init_warp_coeff))

    summary = count_v38_hybrid_asvd_unique_parameters(macro_model=macro_model, micro_model=micro_model)
    if int(summary["micro_shared_ptr_matches"]) != 162:
        raise RuntimeError(f"Expected 162 shared pointer matches in V4.0 ASVD Micro, got {summary['micro_shared_ptr_matches']}!")
    if int(summary["physical_dedup_float_params"]) != int(summary["total_unique_cascade_params"]):
        raise RuntimeError("V4.0 ASVD physical dedup mismatch!")
    if int(summary["total_unique_cascade_params"]) >= int(max_total_cascade_params):
        raise RuntimeError(
            f"V4.0 ASVD Total Cascade params ({summary['total_unique_cascade_params']:,}) >= budget ({max_total_cascade_params:,})!"
        )
    return micro_model, shared_refs, summary


@torch.no_grad()
def build_v40_operator_svd_soup_sd(
    template_model: nn.Module,
    sd_a: Mapping[str, Any],
    sd_b: Mapping[str, Any],
    alpha_b: float,
    max_unique_params: int = 14_000_000,
) -> Dict[str, torch.Tensor]:
    """Exact operator-space soup `(1 - alpha_b) * dW_a + alpha_b * dW_b -> SVD_r` for `V4.0` models."""
    from prophet_flow.models.v36_duallora_cascade import (
        extract_operator_deltas_generic,
        project_operator_dicts_generic_,
    )

    clean_a = _clean_checkpoint_sd(sd_a)
    clean_b = _clean_checkpoint_sd(sd_b)
    verify_compact_blocklora_checkpoint_dict(clean_a, max_micro_unique_params=max_unique_params)
    verify_compact_blocklora_checkpoint_dict(clean_b, max_micro_unique_params=max_unique_params)

    saved_sd = {k: v.clone() for k, v in template_model.state_dict().items()}
    try:
        load_v40_compact_blocklora_any_model(
            template_model, clean_a, max_unique_params=max_unique_params, allow_missing_v40_heads=False
        )
        dw_a = extract_operator_deltas_generic(template_model)

        load_v40_compact_blocklora_any_model(
            template_model, clean_b, max_unique_params=max_unique_params, allow_missing_v40_heads=False
        )
        dw_b = extract_operator_deltas_generic(template_model)

        w_a = 1.0 - float(alpha_b)
        w_b = float(alpha_b)
        dw_mix = {k: (w_a * dw_a[k] + w_b * dw_b[k]) for k in dw_b.keys()}

        full_mix: Dict[str, torch.Tensor] = {}
        for k, vb in clean_b.items():
            if ".parametrizations." in k:
                continue
            va = clean_a.get(k)
            if k == "warp_coeff_buf":
                # Linearly blend pullback warp `(1 - alpha_b) * gamma_a + alpha_b * gamma_b` so the
                # semi-direct exponential pullback matches `(1 - alpha_b) * w_cart_a + alpha_b * w_cart_b` to O(||eps||^2)!
                if va is not None and torch.is_floating_point(vb):
                    full_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
                else:
                    full_mix[k] = (w_b * vb.float()).to(dtype=vb.dtype) if torch.is_tensor(vb) else vb
            elif va is not None and torch.is_floating_point(vb):
                full_mix[k] = (w_a * va.float() + w_b * vb.float()).to(dtype=vb.dtype)
            else:
                full_mix[k] = vb.clone() if isinstance(vb, torch.Tensor) else vb

        project_operator_dicts_generic_(
            target_model=template_model,
            operator_deltas_fp32=dw_mix,
            fullrank_sd=full_mix,
        )
        out_sd = {
            k: v.detach().cpu().clone()
            for k, v in template_model.state_dict().items()
            if ".tp." not in k and not k.endswith("species_cov_radii")
        }
        verify_compact_blocklora_checkpoint_dict(out_sd, max_micro_unique_params=max_unique_params)
        return out_sd
    finally:
        template_model.load_state_dict(saved_sd, strict=False)
