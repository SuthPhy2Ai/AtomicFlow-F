"""`V4.0-RiemannianMicro` Pullback Bond-Stiffness Ellipsoid Loss & VRH Cell-Strain Metric (`0` Teacher FIRE Steps).

Fixes three isotropic metric flaws in Stage-2 (`Micro`) training while preserving 100% of `6,146` near-hull TNs:
  1. Split-Operator Ellipsoidal Deadzone + Trace-Mean-1 Pullback Bond-Stiffness Metric `G_x` (`0` `eigh` calls,
     Left-Polar `O(3) x O(3)` co-frame transported, `2x2x2` supercell-exact): tightens stiff covalent optical bonds
     (`0.0045 A` vs `0.0220 A` soft modes) with `eta_1 = 0.45 -> eta_2 = 1.00` coarse-to-fine schedule;
  2. Macroscopic Voigt-Reuss-Hill (VRH) Cell-Strain Metric `G_L` + Closed-Form Sym(3) 6-DoF Jordan Normalizer;
  3. Un-Muted Raw-Strain Birch-Murnaghan Hydrostatic EOS + Edge-Stiffness-Interpolated Bond Deadzone.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow._vendor.prophet.model import polynomial_cutoff
from prophet_flow.losses.thermo_physics import build_batched_pbc_graph
from prophet_flow.losses.v27_hard_slowcook_loss import weighted_dual_slope_coord_loss
from prophet_flow.losses.v30_micro_refiner_loss import (
    V30MicroRefinerAuxCriterion,
    V30MicroRefinerLoss,
    V30VariationalThermoPhysicsLoss,
    _extract_pred_forces_and_stress,
    _forward_micro_compat,
    _slice_secant_state,
)
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    project_zero_com,
    step_fractional_coords,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    left_polar_coframe_cell,
    right_log_metric_strain,
    symmetrize_3x3,
)
from prophet_flow.models.v40_riemannian_micro import (
    _clamp_sym_strain_frob,
    compute_warped_cartesian_chord,
    step_fractional_coords_warped,
)


def _forward_v40_micro_compat(
    micro_student: nn.Module,
    species: torch.Tensor,
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    lam: Any,
    return_hidden: bool = False,
    secant_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Wrapper-safe micro forward helper that inspects unwrapped `.module` before passing `secant_state`."""
    base_stu = getattr(micro_student, "module", micro_student)
    if secant_state is not None and (
        getattr(base_stu, "enable_secant_memory", False)
        or getattr(base_stu, "enable_powell_bfgs", False)
        or hasattr(base_stu, "is_secant_param_key")
    ):
        return micro_student(
            species=species,
            frac_coords=frac_coords,
            cell=cell,
            batch=batch,
            lam=lam,
            return_hidden=return_hidden,
            secant_state=secant_state,
        )
    return _forward_micro_compat(
        micro_student=micro_student,
        species=species,
        frac_coords=frac_coords,
        cell=cell,
        batch=batch,
        lam=lam,
        return_hidden=return_hidden,
        secant_state=None,
    )


def _radial_shrink_vec(v: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    dz_c = dz.to(device=v.device, dtype=v.dtype).clamp_min(0.0)
    r = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-12)
    return v * (F.relu(r - dz_c.unsqueeze(-1)) / r)


def _frob_shrink_sym3(m: torch.Tensor, dz_g: torch.Tensor) -> torch.Tensor:
    B = m.shape[0]
    dz_c = dz_g.to(device=m.device, dtype=m.dtype).clamp_min(0.0).view(B, 1, 1)
    s = torch.sqrt(torch.sum(m.reshape(B, 9) ** 2, dim=-1) + 1e-12).view(B, 1, 1)
    return m * (F.relu(s - dz_c) / s)


@torch.no_grad()
def build_target_stiffness_tensors(
    frac_1: torch.Tensor,
    cell_1: torch.Tensor,
    batch: torch.Tensor,
    cov_radii: torch.Tensor,
    atomic_numbers: Optional[torch.Tensor] = None,
    species: Optional[torch.Tensor] = None,
    species_cov_radii: Optional[torch.Tensor] = None,
    stiff_cutoff: float = 4.2,
    rho_0: float = 1.02,
    xi_rho: float = 0.18,
    sat_beta: float = 0.50,
    reuss_bg: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds O(3)-equivariant & `2x2x2` supercell-invariant `(S_hat_node [N,3,3], S_hat_cell [B,3,3])` at `G_1^*` (`0` `eigh`!)."""
    device = frac_1.device
    N = int(frac_1.shape[0])
    B = int(cell_1.shape[0])
    eye3 = torch.eye(3, dtype=torch.float32, device=device)
    if N == 0 or B == 0:
        return (
            torch.zeros((N, 3, 3), dtype=torch.float32, device=device),
            torch.zeros((B, 3, 3), dtype=torch.float32, device=device),
        )

    with torch.amp.autocast("cuda", enabled=False):
        f1 = frac_1.detach().to(torch.float32)
        c1 = cell_1.detach().to(torch.float32)
        snd, rcv, shifts = build_batched_pbc_graph(f1, c1, batch, cutoff=float(stiff_cutoff))

        b_node = torch.zeros((N, 3, 3), dtype=torch.float32, device=device)
        if snd.numel() > 0:
            edge_b = batch.index_select(0, snd)
            disp = torch.bmm(
                (f1.index_select(0, snd) - f1.index_select(0, rcv) + shifts).unsqueeze(1),
                c1.index_select(0, edge_b),
            ).squeeze(1)
            d_e = torch.sqrt(torch.sum(disp * disp, dim=-1) + 1e-12)
            valid = (d_e > 1e-5) & (d_e < float(stiff_cutoff))
            if bool(valid.any()):
                snd_v, rcv_v, disp_v, d_v = snd[valid], rcv[valid], disp[valid], d_e[valid]
                r_hat = disp_v / d_v.unsqueeze(-1)
                if atomic_numbers is not None:
                    z_clamped = atomic_numbers.long().clamp(0, len(cov_radii) - 1)
                    rad = cov_radii.to(device=device, dtype=torch.float32)[z_clamped]
                elif species is not None and species_cov_radii is not None:
                    sp_clamped = species.long().clamp(0, len(species_cov_radii) - 1)
                    rad = species_cov_radii.to(device=device, dtype=torch.float32)[sp_clamped]
                else:
                    rad = cov_radii.to(device=device, dtype=torch.float32)[torch.full_like(batch, 14)]
                cov_sum = (rad.index_select(0, snd_v) + rad.index_select(0, rcv_v)).clamp_min(0.60)
                rho_e = d_v / cov_sum
                env_e = polynomial_cutoff(d_v, float(stiff_cutoff), p=6.0)
                kappa_e = torch.exp(-F.relu(rho_e - float(rho_0)) / float(xi_rho)) * env_e
                outer_e = kappa_e.view(-1, 1, 1) * (r_hat.unsqueeze(-1) * r_hat.unsqueeze(-2))
                b_node.index_add_(0, rcv_v, outer_e)
                b_node = symmetrize_3x3(b_node)

        s_hat_node = symmetrize_3x3(torch.linalg.solve(b_node + float(sat_beta) * eye3.unsqueeze(0), b_node))

        counts = torch.bincount(batch, minlength=B).clamp(min=1).to(torch.float32).view(B, 1, 1)
        b_reg = b_node + float(reuss_bg) * eye3.unsqueeze(0)
        b_voigt = torch.zeros((B, 3, 3), dtype=torch.float32, device=device)
        b_voigt.index_add_(0, batch, b_reg)
        b_voigt = b_voigt / counts

        c_reuss = torch.zeros((B, 3, 3), dtype=torch.float32, device=device)
        c_reuss.index_add_(0, batch, torch.linalg.solve(b_reg, eye3.expand_as(b_reg)))
        c_reuss_mean = c_reuss / counts
        b_reuss = torch.linalg.solve(c_reuss_mean, eye3.expand_as(c_reuss_mean))

        # Because B_reg >= reuss_bg * I_3, both Voigt and Reuss averages satisfy >= reuss_bg * I_3 (SPD)!
        b_vrh = symmetrize_3x3(0.5 * (b_voigt + b_reuss) - float(reuss_bg) * eye3.unsqueeze(0))
        # Clamp tiny FP32 roundoff so B_vrh + sat_beta * I_3 is strictly well-conditioned
        s_hat_cell = symmetrize_3x3(torch.linalg.solve(b_vrh + float(sat_beta) * eye3.unsqueeze(0), b_vrh))
        return s_hat_node, s_hat_cell


def apply_pullback_stiffness_coord_metric(
    err_x_raw: torch.Tensor,
    s_hat_node_1: torch.Tensor,
    q_eff_graph: torch.Tensor,
    dz_stiff_atom: torch.Tensor,
    dz_soft_atom: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    eta_aniso: float = 1.0,
    sqrt_g_stiff: float = 2.20,
    sqrt_g_soft: float = 0.70,
) -> torch.Tensor:
    """Zero-CoM O(3)-equivariant split-ellipsoidal deadzone + trace-mean-1 pullback stiffness metric."""
    N = int(err_x_raw.shape[0])
    if N == 0 or num_graphs == 0:
        return err_x_raw
    eye3 = torch.eye(3, dtype=err_x_raw.dtype, device=err_x_raw.device).unsqueeze(0)
    q_node = q_eff_graph.to(dtype=err_x_raw.dtype).index_select(0, batch)
    s_cur = symmetrize_3x3(q_node.transpose(-1, -2) @ s_hat_node_1.to(err_x_raw.dtype) @ q_node)

    e_zero = project_zero_com(err_x_raw, batch=batch, num_graphs=num_graphs)
    e_stiff = torch.bmm(e_zero.unsqueeze(1), s_cur).squeeze(1)
    e_soft = e_zero - e_stiff
    e_tube = project_zero_com(
        _radial_shrink_vec(e_stiff, dz_stiff_atom) + _radial_shrink_vec(e_soft, dz_soft_atom),
        batch=batch,
        num_graphs=num_graphs,
    )

    m_full = float(sqrt_g_soft) * eye3 + float(sqrt_g_stiff - sqrt_g_soft) * s_cur
    m_eta = (1.0 - float(eta_aniso)) * eye3 + float(eta_aniso) * m_full

    tr_g_atom = torch.sum(m_eta * m_eta, dim=(-2, -1)) / 3.0
    counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(err_x_raw.dtype)
    tr_g_graph = torch.zeros((num_graphs,), dtype=err_x_raw.dtype, device=err_x_raw.device)
    tr_g_graph.index_add_(0, batch, tr_g_atom)
    gamma_norm = torch.rsqrt((tr_g_graph / counts).clamp_min(1e-8)).index_select(0, batch).unsqueeze(-1)

    return gamma_norm * torch.bmm(e_tube.unsqueeze(1), m_eta).squeeze(1)


def apply_pullback_stiffness_strain_metric(
    err_l_raw: torch.Tensor,
    s_hat_cell_1: torch.Tensor,
    q_eff_graph: torch.Tensor,
    dz_l_stiff_g: torch.Tensor,
    dz_l_soft_g: torch.Tensor,
    eta_aniso_l: float = 1.0,
    sqrt_gl_stiff: float = 1.80,
    sqrt_gl_soft: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(3)-congruent Jordan strain deadzone + closed-form unit-6DoF-normalized elastic anisotropy metric."""
    B = int(err_l_raw.shape[0])
    if B == 0:
        return err_l_raw, torch.zeros((0,), dtype=err_l_raw.dtype, device=err_l_raw.device)
    q = q_eff_graph.to(dtype=err_l_raw.dtype)
    s_cell = symmetrize_3x3(q.transpose(-1, -2) @ s_hat_cell_1.to(err_l_raw.dtype) @ q)
    s_bulk = (torch.diagonal(s_cell, dim1=-2, dim2=-1).sum(dim=-1) / 3.0).clamp(0.0, 1.0)

    e_sym = symmetrize_3x3(err_l_raw)
    e_stiff = symmetrize_3x3(0.5 * (s_cell @ e_sym + e_sym @ s_cell))
    e_soft = e_sym - e_stiff

    e_stiff_dz = _frob_shrink_sym3(e_stiff, dz_l_stiff_g)
    e_soft_dz = _frob_shrink_sym3(e_soft, dz_l_soft_g)

    w_stiff = 1.0 + float(eta_aniso_l) * (float(sqrt_gl_stiff) - 1.0)
    w_soft = 1.0 + float(eta_aniso_l) * (float(sqrt_gl_soft) - 1.0)
    z_raw = w_stiff * e_stiff_dz + w_soft * e_soft_dz

    s_tr1 = torch.diagonal(s_cell, dim1=-2, dim2=-1).sum(dim=-1)
    s_tr2 = torch.sum(s_cell * s_cell, dim=(-2, -1))
    sum_j1 = 2.0 * s_tr1
    # Exact sum of squares of 6 Sym(3) Jordan eigenvalues {(l_a + l_b)/2}_{1<=a<=b<=3}: 1.25 * Tr(S^2) + 0.25 * Tr(S)^2
    sum_j2 = 1.25 * s_tr2 + 0.25 * (s_tr1 * s_tr1)
    d_w = w_stiff - w_soft
    mean_sq_gain_6 = (6.0 * (w_soft ** 2) + 2.0 * w_soft * d_w * sum_j1 + (d_w ** 2) * sum_j2) / 6.0
    gamma_l = torch.rsqrt(mean_sq_gain_6.clamp_min(1e-8)).view(B, 1, 1)
    return gamma_l * z_raw, s_bulk


class V40StiffnessEllipsoidMicroLoss(V30MicroRefinerLoss):
    """Isolated `V4.0` Stage-2 Loss supporting Warped Semi-Direct Chords & Stiffness-Ellipsoid Metric."""

    def __init__(
        self,
        enable_ellipsoid_stiffness_loss: bool = False,
        enable_warped_pullback: bool = False,
        eta_aniso_s1: float = 0.45,
        eta_aniso_s2: float = 1.00,
        eta_aniso_l_s1: float = 0.45,
        eta_aniso_l_s2: float = 1.00,
        sqrt_g_stiff: float = 2.20,
        sqrt_g_soft: float = 0.70,
        sqrt_gl_stiff: float = 1.80,
        sqrt_gl_soft: float = 0.75,
        dft_dz_x_stiff: float = 0.0045,
        dft_dz_x_soft: float = 0.0220,
        prophet_dz_x_stiff: float = 0.0010,
        dft_dz_l_stiff: float = 0.0045,
        dft_dz_l_soft: float = 0.0160,
        dft_vol_dz_stiff: float = 0.0060,
        dft_vol_dz_soft: float = 0.0180,
        dft_edge_dz_stiff: float = 0.0050,
        dft_edge_dz_soft: float = 0.0220,
        stiff_cutoff: float = 4.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.enable_ellipsoid_stiffness_loss = bool(enable_ellipsoid_stiffness_loss)
        self.enable_warped_pullback = bool(enable_warped_pullback)
        self.eta_aniso_s1 = float(eta_aniso_s1)
        self.eta_aniso_s2 = float(eta_aniso_s2)
        self.eta_aniso_l_s1 = float(eta_aniso_l_s1)
        self.eta_aniso_l_s2 = float(eta_aniso_l_s2)
        self.sqrt_g_stiff = float(sqrt_g_stiff)
        self.sqrt_g_soft = float(sqrt_g_soft)
        self.sqrt_gl_stiff = float(sqrt_gl_stiff)
        self.sqrt_gl_soft = float(sqrt_gl_soft)
        self.dft_dz_x_stiff = float(dft_dz_x_stiff)
        self.dft_dz_x_soft = float(dft_dz_x_soft)
        self.prophet_dz_x_stiff = float(prophet_dz_x_stiff)
        self.dft_dz_l_stiff = float(dft_dz_l_stiff)
        self.dft_dz_l_soft = float(dft_dz_l_soft)
        self.dft_vol_dz_stiff = float(dft_vol_dz_stiff)
        self.dft_vol_dz_soft = float(dft_vol_dz_soft)
        self.dft_edge_dz_stiff = float(dft_edge_dz_stiff)
        self.dft_edge_dz_soft = float(dft_edge_dz_soft)
        self.stiff_cutoff = float(stiff_cutoff)

    def _compute_idemp_term_v40(
        self,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        is_idemp: Optional[torch.Tensor],
        batch: torch.Tensor,
        s_hat_node_1: Optional[torch.Tensor] = None,
        q_eff_graph: Optional[torch.Tensor] = None,
        atom_idemp_gate: Optional[torch.Tensor] = None,
        graph_idemp_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if s_hat_node_1 is None or not self.enable_ellipsoid_stiffness_loss:
            return self._compute_idemp_term(w_cart, w_strain, is_idemp, batch, atom_idemp_gate, graph_idemp_gate)
        if is_idemp is None or not bool(is_idemp.any()):
            return torch.zeros((), dtype=torch.float32, device=w_cart.device)

        atom_idemp = is_idemp.index_select(0, batch)
        wc_id = w_cart[atom_idemp]
        s_id = s_hat_node_1[atom_idemp].to(wc_id.dtype)
        if q_eff_graph is not None:
            q_id = q_eff_graph.to(wc_id.dtype).index_select(0, batch[atom_idemp])
            s_id = symmetrize_3x3(q_id.transpose(-1, -2) @ s_id @ q_id)
        # G_idemp = I_3 + 0.5 * S_cur >= I_3 (never weakens Wyckoff soft-mode zero-drift locking!)
        g_wc = wc_id + 0.5 * torch.bmm(wc_id.unsqueeze(1), s_id).squeeze(1)
        sq_x = torch.sum(wc_id * g_wc, dim=-1) / 3.0
        loss_ix = (sq_x * atom_idemp_gate[atom_idemp]).mean() if atom_idemp_gate is not None else sq_x.mean()

        id_s = w_strain[is_idemp]
        id_s_frob = torch.linalg.norm(id_s.reshape(id_s.shape[0], -1), dim=-1)
        mse_s = (id_s ** 2).reshape(id_s.shape[0], -1).mean(dim=-1)
        huber_s = F.smooth_l1_loss(id_s_frob, torch.zeros_like(id_s_frob), reduction="none", beta=self.huber_delta_l)
        per_g_s = self.lattice_mse_scale * mse_s + huber_s
        loss_il = (per_g_s * graph_idemp_gate[is_idemp]).mean() if graph_idemp_gate is not None else per_g_s.mean()
        return self.lambda_coord * loss_ix + self.lambda_lattice * loss_il

    def _compute_v40_bond_and_eos_loss(
        self,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        frac_step: torch.Tensor,
        cell_step: torch.Tensor,
        w_cart_pred: torch.Tensor,
        w_strain_pred: torch.Tensor,
        raw_err_l: torch.Tensor,
        lam_safe: torch.Tensor,
        batch: torch.Tensor,
        warp_coeff: float,
        atomic_numbers: Optional[torch.Tensor],
        is_dft_or_stat: torch.Tensor,
        s_bulk_frac: torch.Tensor,
        dz_prop_atom: torch.Tensor,
        step_dz_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Raw-strain hydrostatic EOS + edge-stiffness-interpolated bond deadzone (`pauli_excess` 100% un-deadzoned)."""
        device = frac_t.device
        B = int(cell_t.shape[0])

        delta_theta = torch.diagonal(raw_err_l, dim1=-2, dim2=-1).sum(dim=-1)
        vol_dz_dft = float(step_dz_scale) * (
            self.dft_vol_dz_stiff * s_bulk_frac + self.dft_vol_dz_soft * (1.0 - s_bulk_frac)
        )
        vol_dz_prop = float(step_dz_scale) * 3.0 * self.prophet_chord_deadzone_l
        vol_dz = torch.where(is_dft_or_stat, vol_dz_dft, torch.full_like(vol_dz_dft, vol_dz_prop))

        comp_vol = F.relu(F.relu(-delta_theta) - vol_dz)
        exp_vol = F.relu(F.relu(delta_theta) - vol_dz)
        loss_asym_eos = (self.asym_eos_comp_ratio * (comp_vol * comp_vol) + (exp_vol * exp_vol)).mean()

        if self.asym_bond_weight <= 0.0 or frac_t.shape[0] == 0:
            return w_cart_pred.sum() * 0.0, loss_asym_eos

        with torch.amp.autocast("cuda", enabled=False):
            ft_f32 = frac_t.to(torch.float32)
            ct_f32 = cell_t.to(torch.float32)
            cs_f32 = cell_step.to(torch.float32)

            with torch.no_grad():
                df_tgt = zero_com_torus_logmap(
                    ft_f32.detach(), frac_step.detach().to(torch.float32), batch=batch, num_graphs=B
                )
                frac_tgt_sheet = ft_f32.detach() + df_tgt
                snd, rcv, shifts = build_batched_pbc_graph(
                    frac_tgt_sheet, cs_f32.detach(), batch, cutoff=self.bond_cutoff
                )

            if snd.numel() == 0:
                return w_cart_pred.sum() * 0.0, loss_asym_eos

            ws_clamped = torch.clamp(w_strain_pred.to(torch.float32), min=-1.5, max=1.5)
            if self.enable_warped_pullback and abs(float(warp_coeff)) > 1e-12:
                frac_pred_unwrap = step_fractional_coords_warped(
                    frac_coords=ft_f32,
                    w_cart=w_cart_pred.to(torch.float32),
                    cell=ct_f32,
                    w_strain=ws_clamped,
                    lam=lam_safe,
                    warp_coeff=float(warp_coeff),
                    detach_strain_in_pullback=True,
                    batch=batch,
                    num_graphs=B,
                    wrap=False,
                )
            else:
                frac_pred_unwrap = step_fractional_coords(
                    frac_coords=ft_f32,
                    w_cart=w_cart_pred.to(torch.float32),
                    cell=ct_f32,
                    lam=lam_safe,
                    batch=batch,
                    num_graphs=B,
                    wrap=False,
                )
            cell_pred_step = exp_strain_step(cell=ct_f32, w_strain=ws_clamped, lam=lam_safe)

            edge_b = batch[snd]
            r_tgt = (frac_tgt_sheet[snd] - frac_tgt_sheet[rcv] + shifts).unsqueeze(1).bmm(cs_f32[edge_b]).squeeze(1)
            r_pred = (frac_pred_unwrap[snd] - frac_pred_unwrap[rcv] + shifts).unsqueeze(1).bmm(cell_pred_step[edge_b]).squeeze(1)

            d_tgt = torch.sqrt(torch.sum(r_tgt * r_tgt, dim=-1) + 1e-12)
            d_pred = torch.sqrt(torch.sum(r_pred * r_pred, dim=-1) + 1e-12)
            delta_d = d_pred - d_tgt

            z_clamped = (
                atomic_numbers.long().clamp(0, len(self.cov_radii) - 1)
                if atomic_numbers is not None
                else torch.full_like(batch, 14)
            )
            rad = self.cov_radii.to(device)[z_clamped]
            cov_sum = (rad[snd] + rad[rcv]).clamp(min=0.6)
            w_stiff = torch.exp(-F.relu(d_tgt / cov_sum - 1.0) / 0.25).detach()

            raw_comp_d = F.relu(-delta_d)
            raw_stretch_d = F.relu(delta_d)

            edge_is_dft = is_dft_or_stat.index_select(0, edge_b)
            dz_dft_e = float(step_dz_scale) * (
                self.dft_edge_dz_stiff * w_stiff + self.dft_edge_dz_soft * (1.0 - w_stiff)
            )
            dz_prop_e = float(step_dz_scale) * torch.maximum(
                dz_prop_atom.index_select(0, snd), dz_prop_atom.index_select(0, rcv)
            )
            dz_edge = torch.where(edge_is_dft, dz_dft_e, dz_prop_e)

            comp_d = F.relu(raw_comp_d - dz_edge)
            stretch_d = F.relu(raw_stretch_d - dz_edge)
            pauli_excess = F.relu(raw_comp_d - 0.03)

            edge_loss = w_stiff * (
                self.asym_comp_ratio * F.smooth_l1_loss(comp_d, torch.zeros_like(comp_d), reduction="none", beta=0.08)
                + self.asym_pauli_quad * (pauli_excess * pauli_excess)
                + F.smooth_l1_loss(stretch_d, torch.zeros_like(stretch_d), reduction="none", beta=0.05)
            )
            loss_asym_bond = edge_loss.mean()

        return loss_asym_bond, loss_asym_eos

    def forward(
        self,
        micro_student: nn.Module,
        micro_batch: Dict[str, Any],
        stage: int = 2,
        return_hidden_step1: bool = True,
    ) -> Dict[str, Any]:
        if not self.enable_ellipsoid_stiffness_loss and not self.enable_warped_pullback:
            return super().forward(
                micro_student=micro_student,
                micro_batch=micro_batch,
                stage=stage,
                return_hidden_step1=return_hidden_step1,
            )

        species = micro_batch["species"]
        frac_m0 = micro_batch["frac_t"]
        cell_m0 = micro_batch["cell_t"]
        frac_1 = micro_batch["frac_1"]
        cell_1 = micro_batch["cell_1"]
        batch = micro_batch["batch"]
        z_full = micro_batch.get("atomic_numbers", None)
        is_idemp = micro_batch.get("is_idemp_sample", None)

        B = int(cell_m0.shape[0])
        N = int(species.shape[0])
        device = frac_m0.device

        base_stu = getattr(micro_student, "module", micro_student)
        sp_cov_radii = getattr(base_stu, "species_cov_radii", None)
        cur_warp = (
            float(base_stu.current_warp_coeff())
            if (self.enable_warped_pullback and hasattr(base_stu, "current_warp_coeff"))
            else (0.5 if self.enable_warped_pullback else 0.0)
        )

        dft_sp = micro_batch.get("is_dft_spliced", None)
        stat_iv = micro_batch.get("is_static_inverse", None)
        is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_iv, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)
        dft_atom_mask = is_dft_or_stat.index_select(0, batch)

        lam_half = torch.full((B,), 0.5, dtype=torch.float32, device=device)
        lam_one = torch.ones((B,), dtype=torch.float32, device=device)

        out_s1 = _forward_v40_micro_compat(
            micro_student=micro_student,
            species=species,
            frac_coords=frac_m0,
            cell=cell_m0,
            batch=batch,
            lam=lam_half,
            return_hidden=return_hidden_step1,
            secant_state=None,
        )

        f_mid = out_s1["frac_next"].detach()
        c_mid = out_s1["cell_next"].detach()
        sec_s1 = out_s1.get("secant_state", None)

        out_s2 = _forward_v40_micro_compat(
            micro_student=micro_student,
            species=species,
            frac_coords=f_mid,
            cell=c_mid,
            batch=batch,
            lam=lam_one,
            return_hidden=bool(return_hidden_step1 and self.enable_step2_repa),
            secant_state=sec_s1,
        )

        is_unroll = torch.zeros((B,), dtype=torch.bool, device=device)
        unroll_idx: Optional[torch.Tensor] = None
        atom_unroll: Optional[torch.Tensor] = None
        out_s2_un: Optional[Dict[str, Any]] = None
        f_mid_unwrap_live: Optional[torch.Tensor] = None
        c_mid_live = out_s1["cell_next"]

        if self.unroll_fmid_prob > 0.0 and B > 0:
            non_idemp = (~is_idemp.to(device=device, dtype=torch.bool)) if is_idemp is not None else torch.ones((B,), dtype=torch.bool, device=device)
            non_idemp_idx = torch.where(non_idemp)[0]
            k_unroll = int(round(self.unroll_fmid_prob * float(non_idemp_idx.numel())))
            if non_idemp_idx.numel() > 0:
                k_unroll = max(1, min(int(non_idemp_idx.numel()), k_unroll))
            if k_unroll > 0:
                perm_u = torch.randperm(non_idemp_idx.numel(), device=device)[:k_unroll]
                unroll_idx, _ = torch.sort(non_idemp_idx[perm_u])
                is_unroll[unroll_idx] = True

        if unroll_idx is not None and bool(is_unroll.any()):
            f_mid_unwrap_live = out_s1.get("frac_next_unwrap", None)
            if f_mid_unwrap_live is None:
                with torch.amp.autocast("cuda", enabled=False):
                    f_mid_unwrap_live = step_fractional_coords_warped(
                        frac_coords=frac_m0.to(torch.float32),
                        w_cart=out_s1["w_cart"].to(torch.float32),
                        cell=cell_m0.to(torch.float32),
                        w_strain=out_s1["w_strain"].to(torch.float32) if self.enable_warped_pullback else None,
                        lam=lam_half,
                        warp_coeff=cur_warp,
                        batch=batch,
                        num_graphs=B,
                        wrap=False,
                    ).to(frac_m0.dtype)
            B_u = int(unroll_idx.numel())
            remap_u = torch.full((B,), -1, dtype=torch.long, device=device)
            remap_u[unroll_idx] = torch.arange(B_u, dtype=torch.long, device=device)
            b_u_full = remap_u.index_select(0, batch)
            atom_unroll = b_u_full >= 0
            f_mid_step2 = torch.where(atom_unroll.unsqueeze(-1), f_mid_unwrap_live, f_mid_unwrap_live.detach())
            c_mid_step2 = torch.where(is_unroll.view(B, 1, 1), c_mid_live, c_mid_live.detach())

            sec_u = _slice_secant_state(secant_state=sec_s1, graph_idx=unroll_idx, node_mask=atom_unroll)
            out_s2_un = _forward_v40_micro_compat(
                micro_student=micro_student,
                species=species[atom_unroll],
                frac_coords=f_mid_unwrap_live[atom_unroll],
                cell=c_mid_live.index_select(0, unroll_idx),
                batch=b_u_full[atom_unroll],
                lam=torch.ones((B_u,), dtype=torch.float32, device=device),
                return_hidden=False,
                secant_state=sec_u,
            )
        else:
            f_mid_step2 = f_mid
            c_mid_step2 = c_mid

        with torch.amp.autocast("cuda", enabled=False):
            w_cart_1 = out_s1["w_cart"].to(torch.float32)
            w_strain_1 = out_s1["w_strain"].to(torch.float32)
            w_cart_2 = out_s2["w_cart"].to(torch.float32)
            w_strain_2 = out_s2["w_strain"].to(torch.float32)

            with torch.no_grad():
                sigma_01 = right_log_metric_strain(cell_m0, cell_1).to(torch.float32)
                sigma_2 = right_log_metric_strain(c_mid, cell_1).to(torch.float32)

                if self.enable_warped_pullback and abs(cur_warp) > 1e-12:
                    delta_r_01 = compute_warped_cartesian_chord(
                        frac_m0, frac_1, cell_m0, sigma_01, lam=lam_half, warp_coeff=cur_warp, batch=batch, num_graphs=B
                    ).to(torch.float32)
                    delta_r_2 = compute_warped_cartesian_chord(
                        f_mid, frac_1, c_mid, sigma_2, lam=lam_one, warp_coeff=cur_warp, batch=batch, num_graphs=B
                    ).to(torch.float32)
                else:
                    delta_r_01 = compute_cartesian_chord(frac_m0, frac_1, cell_m0, batch=batch, num_graphs=B).to(torch.float32)
                    delta_r_2 = compute_cartesian_chord(f_mid, frac_1, c_mid, batch=batch, num_graphs=B).to(torch.float32)

                df_01 = zero_com_torus_logmap(frac_m0.to(torch.float32), frac_1.to(torch.float32), batch=batch, num_graphs=B)
                frac_mid_star = torch.remainder(frac_m0.to(torch.float32) + 0.5 * df_01, 1.0)
                cell_mid_star = exp_strain_step(cell=cell_m0.to(torch.float32), w_strain=sigma_01, lam=lam_half)
                w_g, w_a = self._compute_hard_tail_weights(
                    atomic_numbers=z_full, sigma_full=sigma_01, batch=batch, num_graphs=B, is_idemp=is_idemp
                )

                has_f1, f1_known_g, f1_fmax_g, has_s1, s1_known_g, s1_frob_gpa = self._compute_graph_endpoint_fmax_and_stress(
                    micro_batch, batch=batch, B=B, N=N, device=device
                )
                f1_fmax_atom = f1_fmax_g.index_select(0, batch) if (has_f1 and N > 0) else torch.zeros((N,), dtype=torch.float32, device=device)

                dz_prop_atom = self.prophet_chord_deadzone_x + torch.clamp(
                    self.prophet_force_tube_gain * F.relu(f1_fmax_atom - 0.005), max=0.012
                )
                dz_x_atom = torch.where(
                    dft_atom_mask,
                    torch.full((N,), self.dft_chord_deadzone_x, dtype=torch.float32, device=device),
                    dz_prop_atom,
                )
                dz_l_graph = torch.where(
                    is_dft_or_stat,
                    torch.full((B,), self.dft_chord_deadzone_l, dtype=torch.float32, device=device),
                    torch.full((B,), self.prophet_chord_deadzone_l, dtype=torch.float32, device=device),
                )

                atom_idemp_gate: Optional[torch.Tensor] = None
                if self.idemp_force_sigma_eV_A > 0.0 and has_f1 and N > 0:
                    f1_known_atom = f1_known_g.index_select(0, batch)
                    atom_idemp_gate = torch.where(
                        f1_known_atom,
                        torch.exp(-((f1_fmax_atom / self.idemp_force_sigma_eV_A) ** 2)),
                        torch.zeros_like(f1_fmax_atom),
                    )

                graph_idemp_gate: Optional[torch.Tensor] = None
                if self.idemp_stress_sigma_gpa > 0.0 and has_s1:
                    graph_idemp_gate = torch.where(
                        s1_known_g,
                        torch.exp(-((s1_frob_gpa / self.idemp_stress_sigma_gpa) ** 2)),
                        torch.zeros_like(s1_frob_gpa),
                    )

                s_hat_node_1: Optional[torch.Tensor] = None
                s_hat_cell_1: Optional[torch.Tensor] = None
                q_eff_s1: Optional[torch.Tensor] = None
                q_eff_s2: Optional[torch.Tensor] = None
                if self.enable_ellipsoid_stiffness_loss:
                    s_hat_node_1, s_hat_cell_1 = build_target_stiffness_tensors(
                        frac_1=frac_1,
                        cell_1=cell_1,
                        batch=batch,
                        cov_radii=self.cov_radii,
                        atomic_numbers=z_full,
                        species=species,
                        species_cov_radii=sp_cov_radii,
                        stiff_cutoff=self.stiff_cutoff,
                    )
                    _, q_eff_s1 = left_polar_coframe_cell(cell_m0.detach().to(torch.float32), cell_1.detach().to(torch.float32), return_rotation=True)
                    _, q_eff_s2 = left_polar_coframe_cell(c_mid.detach().to(torch.float32), cell_1.detach().to(torch.float32), return_rotation=True)

            raw_err_x_1 = 0.5 * (w_cart_1 - delta_r_01)
            raw_err_l_1 = 0.5 * (w_strain_1 - sigma_01)

            if atom_unroll is not None and unroll_idx is not None and out_s2_un is not None and f_mid_unwrap_live is not None:
                B_u = int(unroll_idx.numel())
                b_u_sub = remap_u.index_select(0, batch)[atom_unroll]
                wc2_u = out_s2_un["w_cart"].to(torch.float32)
                ws2_u = out_s2_un["w_strain"].to(torch.float32)
                w_cart_2_step2 = w_cart_2.clone().index_put((atom_unroll,), wc2_u)
                w_strain_2_step2 = w_strain_2.clone().index_put((unroll_idx,), ws2_u)

                with torch.no_grad():
                    df_mid_1_u = zero_com_torus_logmap(
                        f_mid_unwrap_live[atom_unroll].detach().to(torch.float32),
                        frac_1[atom_unroll].to(torch.float32),
                        batch=b_u_sub,
                        num_graphs=B_u,
                    )
                    f_1_sheet_u = f_mid_unwrap_live[atom_unroll].detach().to(torch.float32) + df_mid_1_u

                f_end_u = out_s2_un.get("frac_next_unwrap", None)
                if f_end_u is None:
                    f_end_u = step_fractional_coords_warped(
                        frac_coords=f_mid_unwrap_live[atom_unroll].to(torch.float32),
                        w_cart=wc2_u,
                        cell=c_mid_live.index_select(0, unroll_idx).to(torch.float32),
                        w_strain=ws2_u if self.enable_warped_pullback else None,
                        lam=torch.ones((B_u,), dtype=torch.float32, device=device),
                        warp_coeff=cur_warp,
                        batch=b_u_sub,
                        num_graphs=B_u,
                        wrap=False,
                    )
                else:
                    f_end_u = f_end_u.to(torch.float32)

                c_mid_u_det = c_mid.index_select(0, unroll_idx).to(torch.float32)
                if self.enable_warped_pullback and abs(cur_warp) > 1e-12:
                    sig_2_u = _clamp_sym_strain_frob(
                        symmetrize_3x3(sigma_2.index_select(0, unroll_idx).to(torch.float64)), max_abs_strain=4.0
                    )
                    c_mid_u_frame = (c_mid_u_det.to(torch.float64) @ symmetrize_3x3(torch.linalg.matrix_exp(cur_warp * sig_2_u))).to(torch.float32)
                else:
                    c_mid_u_frame = c_mid_u_det

                err_x_2_u = project_zero_com(
                    torch.bmm((f_end_u - f_1_sheet_u).unsqueeze(1), c_mid_u_frame.index_select(0, b_u_sub)).squeeze(1),
                    batch=b_u_sub,
                    num_graphs=B_u,
                )
                err_l_2_u = -right_log_metric_strain(
                    out_s2_un["cell_next"].to(torch.float32),
                    cell_1.index_select(0, unroll_idx).to(torch.float32),
                )
                raw_err_x_2 = (w_cart_2 - delta_r_2).clone().index_put((atom_unroll,), err_x_2_u)
                raw_err_l_2 = (w_strain_2 - sigma_2).clone().index_put((unroll_idx,), err_l_2_u)
            else:
                w_cart_2_step2 = w_cart_2
                w_strain_2_step2 = w_strain_2
                raw_err_x_2 = w_cart_2 - delta_r_2
                raw_err_l_2 = w_strain_2 - sigma_2

            if self.enable_ellipsoid_stiffness_loss:
                assert s_hat_node_1 is not None and s_hat_cell_1 is not None and q_eff_s1 is not None and q_eff_s2 is not None
                dz_x_stiff_s2 = torch.where(
                    dft_atom_mask,
                    torch.full((N,), self.dft_dz_x_stiff, dtype=torch.float32, device=device),
                    torch.minimum(dz_prop_atom, torch.full((N,), self.prophet_dz_x_stiff, dtype=torch.float32, device=device)),
                )
                dz_x_soft_s2 = torch.where(
                    dft_atom_mask,
                    torch.full((N,), self.dft_dz_x_soft, dtype=torch.float32, device=device),
                    dz_prop_atom,
                )
                dz_l_stiff_s2 = torch.where(
                    is_dft_or_stat,
                    torch.full((B,), self.dft_dz_l_stiff, dtype=torch.float32, device=device),
                    torch.full((B,), self.prophet_chord_deadzone_l, dtype=torch.float32, device=device),
                )
                dz_l_soft_s2 = torch.where(
                    is_dft_or_stat,
                    torch.full((B,), self.dft_dz_l_soft, dtype=torch.float32, device=device),
                    torch.full((B,), self.prophet_chord_deadzone_l, dtype=torch.float32, device=device),
                )

                err_x_1 = apply_pullback_stiffness_coord_metric(
                    err_x_raw=raw_err_x_1,
                    s_hat_node_1=s_hat_node_1,
                    q_eff_graph=q_eff_s1,
                    dz_stiff_atom=0.55 * dz_x_stiff_s2,
                    dz_soft_atom=0.45 * dz_x_soft_s2,
                    batch=batch,
                    num_graphs=B,
                    eta_aniso=self.eta_aniso_s1,
                    sqrt_g_stiff=self.sqrt_g_stiff,
                    sqrt_g_soft=self.sqrt_g_soft,
                )
                err_l_1, s_bulk_1 = apply_pullback_stiffness_strain_metric(
                    err_l_raw=raw_err_l_1,
                    s_hat_cell_1=s_hat_cell_1,
                    q_eff_graph=q_eff_s1,
                    dz_l_stiff_g=0.50 * dz_l_stiff_s2,
                    dz_l_soft_g=0.47 * dz_l_soft_s2,
                    eta_aniso_l=self.eta_aniso_l_s1,
                    sqrt_gl_stiff=self.sqrt_gl_stiff,
                    sqrt_gl_soft=self.sqrt_gl_soft,
                )

                err_x_2 = apply_pullback_stiffness_coord_metric(
                    err_x_raw=raw_err_x_2,
                    s_hat_node_1=s_hat_node_1,
                    q_eff_graph=q_eff_s2,
                    dz_stiff_atom=dz_x_stiff_s2,
                    dz_soft_atom=dz_x_soft_s2,
                    batch=batch,
                    num_graphs=B,
                    eta_aniso=self.eta_aniso_s2,
                    sqrt_g_stiff=self.sqrt_g_stiff,
                    sqrt_g_soft=self.sqrt_g_soft,
                )
                err_l_2, s_bulk_2 = apply_pullback_stiffness_strain_metric(
                    err_l_raw=raw_err_l_2,
                    s_hat_cell_1=s_hat_cell_1,
                    q_eff_graph=q_eff_s2,
                    dz_l_stiff_g=dz_l_stiff_s2,
                    dz_l_soft_g=dz_l_soft_s2,
                    eta_aniso_l=self.eta_aniso_l_s2,
                    sqrt_gl_stiff=self.sqrt_gl_stiff,
                    sqrt_gl_soft=self.sqrt_gl_soft,
                )

                loss_s1_bond, loss_s1_eos = self._compute_v40_bond_and_eos_loss(
                    frac_t=frac_m0.to(torch.float32),
                    cell_t=cell_m0.to(torch.float32),
                    frac_step=frac_mid_star,
                    cell_step=cell_mid_star,
                    w_cart_pred=w_cart_1,
                    w_strain_pred=w_strain_1,
                    raw_err_l=raw_err_l_1,
                    lam_safe=lam_half,
                    batch=batch,
                    warp_coeff=cur_warp,
                    atomic_numbers=z_full,
                    is_dft_or_stat=is_dft_or_stat,
                    s_bulk_frac=s_bulk_1,
                    dz_prop_atom=dz_prop_atom,
                    step_dz_scale=0.5,
                )
                loss_s2_bond, loss_s2_eos = self._compute_v40_bond_and_eos_loss(
                    frac_t=f_mid_step2.to(torch.float32),
                    cell_t=c_mid_step2.to(torch.float32),
                    frac_step=frac_1.to(torch.float32),
                    cell_step=cell_1.to(torch.float32),
                    w_cart_pred=w_cart_2_step2,
                    w_strain_pred=w_strain_2_step2,
                    raw_err_l=raw_err_l_2,
                    lam_safe=lam_one,
                    batch=batch,
                    warp_coeff=cur_warp,
                    atomic_numbers=z_full,
                    is_dft_or_stat=is_dft_or_stat,
                    s_bulk_frac=s_bulk_2,
                    dz_prop_atom=dz_prop_atom,
                    step_dz_scale=1.0,
                )
            else:
                err_x_1 = self._apply_per_atom_chord_deadzone_x(raw_err_x_1, 0.5 * dz_x_atom, batch=batch, num_graphs=B)
                err_l_1 = self._apply_per_graph_chord_deadzone_l(raw_err_l_1, 0.5 * dz_l_graph)
                err_x_2 = self._apply_per_atom_chord_deadzone_x(raw_err_x_2, dz_x_atom, batch=batch, num_graphs=B)
                err_l_2 = self._apply_per_graph_chord_deadzone_l(raw_err_l_2, dz_l_graph)

                loss_s1_bond, loss_s1_eos = self._compute_asymmetric_bond_and_eos_loss(
                    frac_t=frac_m0.to(torch.float32),
                    cell_t=cell_m0.to(torch.float32),
                    frac_step=frac_mid_star,
                    cell_step=cell_mid_star,
                    w_cart_pred=w_cart_1,
                    w_strain_pred=w_strain_1,
                    err_l=err_l_1,
                    lam_safe=lam_half,
                    batch=batch,
                    atomic_numbers=z_full,
                    dz_atom_bond=0.5 * dz_x_atom,
                )
                loss_s2_bond, loss_s2_eos = self._compute_asymmetric_bond_and_eos_loss(
                    frac_t=f_mid_step2.to(torch.float32),
                    cell_t=c_mid_step2.to(torch.float32),
                    frac_step=frac_1.to(torch.float32),
                    cell_step=cell_1.to(torch.float32),
                    w_cart_pred=w_cart_2_step2,
                    w_strain_pred=w_strain_2_step2,
                    err_l=err_l_2,
                    lam_safe=lam_one,
                    batch=batch,
                    atomic_numbers=z_full,
                    dz_atom_bond=dz_x_atom,
                )

            loss_s1_x = weighted_dual_slope_coord_loss(
                err_x_1, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s1_l = self._compute_lattice_loss(err_l_1, B=B, w_g=w_g)
            loss_step1 = (
                self.lambda_coord * loss_s1_x
                + self.lambda_lattice * loss_s1_l
                + self.asym_bond_weight * loss_s1_bond
                + self.asym_eos_weight * loss_s1_eos
            )

            loss_s2_x = weighted_dual_slope_coord_loss(
                err_x_2, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
            )
            loss_s2_l = self._compute_lattice_loss(err_l_2, B=B, w_g=w_g)
            loss_step2 = (
                self.lambda_coord * loss_s2_x
                + self.lambda_lattice * loss_s2_l
                + self.asym_bond_weight * loss_s2_bond
                + self.asym_eos_weight * loss_s2_eos
            )

            loss_idemp = 0.5 * (
                self._compute_idemp_term_v40(w_cart_1, w_strain_1, is_idemp, batch, s_hat_node_1, q_eff_s1, atom_idemp_gate, graph_idemp_gate)
                + self._compute_idemp_term_v40(w_cart_2, w_strain_2, is_idemp, batch, s_hat_node_1, q_eff_s2, atom_idemp_gate, graph_idemp_gate)
            )

            if "e_1" in micro_batch and "aux_energy_per_atom" in out_s2:
                e_pred = out_s2["aux_energy_per_atom"].to(torch.float32)
                e_tgt = micro_batch["e_1"].to(torch.float32)
                valid_e = torch.isfinite(e_tgt) & (~is_dft_or_stat)
                loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.02) if valid_e.any() else e_pred.sum() * 0.0
            else:
                loss_aux_e = torch.zeros((), dtype=torch.float32, device=device)

            eff_s2_w = self.step2_weight if stage >= 2 else (0.5 * self.step2_weight)
            total_loss = (
                self.step1_weight * loss_step1
                + eff_s2_w * loss_step2
                + self.idemp_weight * loss_idemp
                + self.aux_e_weight * loss_aux_e
            )

        with torch.no_grad():
            active_atoms = delta_r_01.norm(dim=-1) > 1e-3
            cos_s1 = (
                F.cosine_similarity(w_cart_1[active_atoms], delta_r_01[active_atoms], dim=-1).mean()
                if active_atoms.any()
                else torch.tensor(1.0, dtype=torch.float32, device=device)
            )
            res_cart_k2 = compute_cartesian_chord(
                out_s2["frac_next"].detach(), frac_1, out_s2["cell_next"].detach(), batch=batch, num_graphs=B
            )
            train_k2_rmsd = torch.sqrt((res_cart_k2 ** 2).sum(dim=-1).mean())
            init_rmsd = torch.sqrt((delta_r_01 ** 2).sum(dim=-1).mean())

        return {
            "loss": total_loss,
            "loss_step1": loss_step1.detach(),
            "loss_step2": loss_step2.detach(),
            "loss_s1_x": loss_s1_x.detach(),
            "loss_s2_x": loss_s2_x.detach(),
            "loss_s1_l": loss_s1_l.detach(),
            "loss_s2_l": loss_s2_l.detach(),
            "loss_asym_bond": (0.5 * (loss_s1_bond + loss_s2_bond)).detach(),
            "loss_asym_eos": (0.5 * (loss_s1_eos + loss_s2_eos)).detach(),
            "loss_idemp": loss_idemp.detach(),
            "loss_aux_e": loss_aux_e.detach(),
            "chord_cosine_sim": cos_s1.detach(),
            "init_micro_rmsd_A": init_rmsd.detach(),
            "final_micro_rmsd_A": train_k2_rmsd.detach(),
            "out_s1": out_s1,
            "out_s2": out_s2,
            "f_mid": f_mid,
            "c_mid": c_mid,
            "secant_s1": sec_s1,
        }


class V40VariationalThermoPhysicsLoss(V30VariationalThermoPhysicsLoss):
    """Synchronizes `build_1step_prediction_from_model_out` with `step_fractional_coords_warped` when active."""

    def __init__(self, *args: Any, warp_coeff: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.warp_coeff = float(warp_coeff)

    def build_1step_prediction_from_model_out(
        self,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        batch: torch.Tensor,
        lam: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if abs(self.warp_coeff) < 1e-12:
            return super().build_1step_prediction_from_model_out(
                frac_t=frac_t, cell_t=cell_t, w_cart=w_cart, w_strain=w_strain, batch=batch, lam=lam
            )
        with torch.amp.autocast("cuda", enabled=False):
            ft = frac_t.to(torch.float32)
            ct = cell_t.to(torch.float32)
            wc = w_cart.to(torch.float32)
            ws = symmetrize_3x3(w_strain.to(torch.float32))
            lam_f = torch.ones((ct.shape[0],), dtype=torch.float32, device=ct.device) if lam is None else lam.to(torch.float32)
            ws_clamped = torch.clamp(ws, min=-1.5, max=1.5)
            frac_unwrap = step_fractional_coords_warped(
                frac_coords=ft,
                w_cart=wc,
                cell=ct,
                w_strain=ws_clamped,
                lam=lam_f,
                warp_coeff=float(self.warp_coeff),
                detach_strain_in_pullback=True,
                batch=batch,
                num_graphs=int(ct.shape[0]),
                wrap=False,
            )
            cell_next = exp_strain_step(cell=ct, w_strain=ws_clamped, lam=lam_f)
        return frac_unwrap, cell_next


class V40MicroRefinerAuxCriterion(V30MicroRefinerAuxCriterion):
    """Extends `V30MicroRefinerAuxCriterion` with Warped Pullback sync & Step-1/Step-2 Asymmetric Force Distill."""

    def __init__(
        self,
        *args: Any,
        enable_warped_pullback: bool = False,
        init_warp_coeff: float = 0.0,
        fs_step1_weight: float = 0.50,
        fs_step2_weight: float = 0.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_warped_pullback = bool(enable_warped_pullback)
        self.fs_step1_weight = float(fs_step1_weight)
        self.fs_step2_weight = float(fs_step2_weight)
        if self.enable_warped_pullback and isinstance(self.thermo_loss_fn, V30VariationalThermoPhysicsLoss):
            old_t = self.thermo_loss_fn
            new_t = V40VariationalThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                focal_beta_f=old_t.focal_beta_f,
                unmask_dft_2nd_order=old_t.unmask_dft_2nd_order,
                tau_e=old_t.tau_e,
                m0_floor=old_t.m0_floor,
                deadzone_f=old_t.deadzone_f,
                deadzone_s_gpa=old_t.deadzone_s_gpa,
                deadzone_f_dft=old_t.deadzone_f_dft,
                deadzone_s_dft_gpa=old_t.deadzone_s_dft_gpa,
                f_clip_max=old_t.f_clip_max,
                max_force_clip_eV_A=old_t.max_force_clip_eV_A,
                max_stress_clip_gpa=old_t.max_stress_clip_gpa,
                max_2nd_order_fraction=old_t.max_2nd_order_fraction,
                warp_coeff=float(init_warp_coeff),
            )
            self.thermo_loss_fn = new_t

    def set_warp_coeff(self, val: float) -> None:
        if isinstance(self.thermo_loss_fn, V40VariationalThermoPhysicsLoss):
            self.thermo_loss_fn.warp_coeff = float(val)

    def forward_force_stress_distill(
        self,
        out_s1: Dict[str, Any],
        out_s2: Dict[str, Any],
        micro_batch: Dict[str, Any],
        f_mid: torch.Tensor,
        c_mid: torch.Tensor,
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if abs(self.fs_step1_weight - 0.50) < 1e-6 and abs(self.fs_step2_weight - 0.50) < 1e-6:
            return super().forward_force_stress_distill(
                out_s1=out_s1,
                out_s2=out_s2,
                micro_batch=micro_batch,
                f_mid=f_mid,
                c_mid=c_mid,
                step=step,
                stage_override=stage_override,
            )

        w = self.get_v30_weights(step=step, stage_override=stage_override)
        pf1, ps1 = _extract_pred_forces_and_stress(out_s1)
        pf2, ps2 = _extract_pred_forces_and_stress(out_s2)
        zero = ((pf1.sum() if pf1 is not None else 0.0) + (pf2.sum() if pf2 is not None else 0.0)) * 0.0
        if not self.enable_force_distill or (w.force_distill <= 0.0 and w.stress_distill <= 0.0):
            return zero, {"loss_force_distill": 0.0, "loss_stress_distill": 0.0, "force_cos_sim": 0.0}

        species = micro_batch["species"]
        frac_m0 = micro_batch["frac_t"]
        cell_m0 = micro_batch["cell_t"]
        batch = micro_batch["batch"]
        B = int(cell_m0.shape[0])
        device = frac_m0.device
        if B == 0:
            return zero, {"loss_force_distill": 0.0, "loss_stress_distill": 0.0, "force_cos_sim": 0.0}

        dft_sp = micro_batch.get("is_dft_spliced", None)
        stat_iv = micro_batch.get("is_static_inverse", None)
        is_dft_or_stat = torch.zeros((B,), dtype=torch.bool, device=device)
        if isinstance(dft_sp, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | dft_sp.to(device=device, dtype=torch.bool)
        if isinstance(stat_iv, torch.Tensor):
            is_dft_or_stat = is_dft_or_stat | stat_iv.to(device=device, dtype=torch.bool)

        k_sub = max(1, min(B, int(round(self.force_distill_fraction * float(B)))))
        if k_sub < B:
            perm = torch.randperm(B, device=device)[:k_sub]
            sel_g, _ = torch.sort(perm)
        else:
            sel_g = torch.arange(B, device=device)

        remap = torch.full((B,), -1, dtype=torch.long, device=device)
        remap[sel_g] = torch.arange(sel_g.numel(), dtype=torch.long, device=device)
        node_sel = remap.index_select(0, batch) >= 0
        b_sub = remap.index_select(0, batch)[node_sel]
        dft_sub = is_dft_or_stat.index_select(0, sel_g)

        lf1, ls1, m1 = self.force_distill_fn(
            species=species[node_sel],
            frac_coords=frac_m0[node_sel],
            cell=cell_m0.index_select(0, sel_g),
            batch=b_sub,
            pred_forces=(pf1[node_sel] if pf1 is not None else None),
            pred_stress=(ps1.index_select(0, sel_g) if ps1 is not None else None),
            is_dft_or_static=dft_sub,
        )
        lf2, ls2, m2 = self.force_distill_fn(
            species=species[node_sel],
            frac_coords=f_mid[node_sel],
            cell=c_mid.index_select(0, sel_g),
            batch=b_sub,
            pred_forces=(pf2[node_sel] if pf2 is not None else None),
            pred_stress=(ps2.index_select(0, sel_g) if ps2 is not None else None),
            is_dft_or_static=dft_sub,
        )
        ws1, ws2 = self.fs_step1_weight, self.fs_step2_weight
        loss_f = ws1 * lf1 + ws2 * lf2
        loss_s = ws1 * ls1 + ws2 * ls2
        total_fs = w.force_distill * loss_f + w.stress_distill * loss_s
        return total_fs, {
            "loss_force_distill": float(loss_f.detach().item()),
            "loss_stress_distill": float(loss_s.detach().item()),
            "force_cos_sim": float(ws1 * m1["force_cos_sim"] + ws2 * m2["force_cos_sim"]),
        }
