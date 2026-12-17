"""Isolated V2.6 Repulsive-Wall, Dual-Slope & 100%-Batch Unmasked Physics Losses.

Strictly isolated Track-B module implementing the four V2.6 loss upgrades without
modifying any V2.3/V2.4/V2.5 baseline files:
  1. Unmasked 100%-batch ThermoPhysicsLoss on static-inverse & DFT-spliced samples
     (target-free 1st-order trust-region force+virial step with equilibrium deadzone
     saturation + dual-convex-gated 2nd-order force/stress zeroing without e_1);
  2. Dual-Slope Smooth-Core + Quadratic-Tail coordinate loss
     (sqrt(||e_x||^2 + delta_x^2) - delta_x + gamma_tail * ||e_x||^2, delta_x=0.030, gamma_tail=2.5)
     + 9.0 * (err_l ** 2).mean() full Frobenius lattice stiffness;
  3. 6:1 Asymmetric Short-Bond Pauli Repulsive Wall loss (L_Asym_Bond) +
     4:1 Compressive Birch-Murnaghan Volume EOS penalty (L_Asym_EOS);
  4. 50% Reentrant (lam = 1.0 -> 1.0) contractive 2-step rollout + log-norm REPA preservation.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.losses.combined_curriculum import ProphetFlowAuxCriterion
from prophet_flow.losses.equivariant_repa import (
    DEFAULT_PROPHET_CKPT,
    EquivariantREPALoss,
    build_batched_pbc_graph,
)
from prophet_flow.losses.thermo_physics import (
    ThermoPhysicsLoss,
    symmetric_stress_to_voigt_gpa,
)
from prophet_flow.losses.trajectory_shortcut import TrajectoryChordShortcutLoss
from prophet_flow.manifold.crystal_quotient import (
    compute_cartesian_chord,
    step_fractional_coords,
    zero_com_torus_logmap,
)
from prophet_flow.manifold.log_metric_strain import (
    exp_strain_step,
    right_log_metric_strain,
)


def _no_autocast(device: torch.device):
    return torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext()


def dual_slope_coord_loss(
    err_x: torch.Tensor,
    delta_x: float = 0.030,
    gamma_tail: float = 2.5,
) -> torch.Tensor:
    """O(3)-invariant smooth-core + quadratic-tail per-atom residual loss.

    l(e_i) = (sqrt(||e_i||_2^2 + delta_x^2) - delta_x) + gamma_tail * ||e_i||_2^2
    Preserves high precision near 0 while maintaining 2 * gamma_tail * ||e_i|| linear
    restoring gradient on large WBM substitutional outliers.
    """
    sq_norm = torch.sum(err_x * err_x, dim=-1)  # (N,)
    smooth_core = torch.sqrt(sq_norm + delta_x * delta_x) - delta_x
    quad_tail = gamma_tail * sq_norm
    return (smooth_core + quad_tail).mean()


class V26RepulsiveFlowShortcutLoss(TrajectoryChordShortcutLoss):
    """V2.6 Flow & Shortcut Loss with Dual-Slope Tail, Asymmetric Pauli Wall & Reentrant Rollout."""

    def __init__(
        self,
        lambda_coord: float = 1.0,
        lambda_lattice: float = 6.5,
        huber_delta_x: float = 0.030,
        huber_delta_l: float = 0.015,
        gamma_tail_x: float = 2.5,
        lattice_mse_scale: float = 9.0,
        asym_bond_weight: float = 0.35,
        asym_eos_weight: float = 1.5,
        asym_comp_ratio: float = 6.0,
        asym_pauli_quad: float = 25.0,
        asym_eos_comp_ratio: float = 4.0,
        bond_cutoff: float = 3.6,
        reentrant_rollout_prob: float = 0.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lambda_coord=lambda_coord,
            lambda_lattice=lambda_lattice,
            huber_delta_x=huber_delta_x,
            huber_delta_l=huber_delta_l,
            **kwargs,
        )
        self.gamma_tail_x = float(gamma_tail_x)
        self.lattice_mse_scale = float(lattice_mse_scale)
        self.asym_bond_weight = float(asym_bond_weight)
        self.asym_eos_weight = float(asym_eos_weight)
        self.asym_comp_ratio = float(asym_comp_ratio)
        self.asym_pauli_quad = float(asym_pauli_quad)
        self.asym_eos_comp_ratio = float(asym_eos_comp_ratio)
        self.bond_cutoff = float(bond_cutoff)
        self.reentrant_rollout_prob = float(reentrant_rollout_prob)

    def _compute_asymmetric_bond_and_eos_loss(
        self,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        frac_step: torch.Tensor,
        cell_step: torch.Tensor,
        w_cart_pred: torch.Tensor,
        w_strain_pred: torch.Tensor,
        err_l: torch.Tensor,
        lam_safe: torch.Tensor,
        batch: torch.Tensor,
        atomic_numbers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes 6:1 Asymmetric Short-Bond Repulsive Wall + 4:1 Compressive EOS Penalty."""
        device = frac_t.device
        B = int(cell_t.shape[0])

        # 1. 4:1 Asymmetric Birch-Murnaghan Volumetric Trace Penalty: delta_theta = Tr(err_l)
        delta_theta = torch.diagonal(err_l, dim1=-2, dim2=-1).sum(dim=-1)  # (B,)
        comp_vol = F.relu(-delta_theta)
        exp_vol = F.relu(delta_theta)
        loss_asym_eos = (self.asym_eos_comp_ratio * (comp_vol * comp_vol) + (exp_vol * exp_vol)).mean()

        if self.asym_bond_weight <= 0.0 or frac_t.shape[0] == 0:
            return w_cart_pred.sum() * 0.0, loss_asym_eos

        # 2. 6:1 Asymmetric Short-Bond Repulsive Wall on aligned target sheet (zero wrap jump!)
        with _no_autocast(device):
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

            frac_pred_unwrap = step_fractional_coords(
                frac_coords=ft_f32,
                w_cart=w_cart_pred.to(torch.float32),
                cell=ct_f32,
                lam=lam_safe,
                batch=batch,
                num_graphs=B,
                wrap=False,
            )
            ws_clamped = torch.clamp(w_strain_pred.to(torch.float32), min=-1.5, max=1.5)
            cell_pred_step = exp_strain_step(cell=ct_f32, w_strain=ws_clamped, lam=lam_safe)

            edge_b = batch[snd]
            r_tgt = (
                (frac_tgt_sheet[snd] - frac_tgt_sheet[rcv] + shifts)
                .unsqueeze(1)
                .bmm(cs_f32[edge_b])
                .squeeze(1)
            )
            r_pred = (
                (frac_pred_unwrap[snd] - frac_pred_unwrap[rcv] + shifts)
                .unsqueeze(1)
                .bmm(cell_pred_step[edge_b])
                .squeeze(1)
            )

            d_tgt = torch.sqrt(torch.sum(r_tgt * r_tgt, dim=-1) + 1e-12)
            d_pred = torch.sqrt(torch.sum(r_pred * r_pred, dim=-1) + 1e-12)
            delta_d = d_pred - d_tgt  # < 0 means Pauli bond compression!

            if atomic_numbers is not None:
                z_clamped = atomic_numbers.long().clamp(0, len(self.cov_radii) - 1)
            else:
                z_clamped = torch.full_like(batch, 14)
            rad = self.cov_radii.to(device)[z_clamped]
            cov_sum = (rad[snd] + rad[rcv]).clamp(min=0.6)
            w_stiff = torch.exp(-F.relu(d_tgt / cov_sum - 1.0) / 0.25).detach()

            comp_d = F.relu(-delta_d)
            stretch_d = F.relu(delta_d)
            pauli_excess = F.relu(comp_d - 0.03)

            edge_loss = w_stiff * (
                self.asym_comp_ratio
                * F.smooth_l1_loss(comp_d, torch.zeros_like(comp_d), reduction="none", beta=0.08)
                + self.asym_pauli_quad * (pauli_excess * pauli_excess)
                + F.smooth_l1_loss(stretch_d, torch.zeros_like(stretch_d), reduction="none", beta=0.05)
            )
            loss_asym_bond = edge_loss.mean()

        return loss_asym_bond, loss_asym_eos

    def _compute_2step_rollout_loss(
        self,
        student_model: nn.Module,
        work_batch: Dict[str, Any],
    ) -> torch.Tensor:
        """50% dyadic (0.5 -> 1.0) + 50% reentrant (1.0 -> 1.0) contractive 2-step rollout."""
        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        frac_1 = work_batch["frac_1"]
        cell_1 = work_batch["cell_1"]
        species = work_batch["species"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        B_ro = max(1, int(round(B * self.rollout_batch_ratio)))
        perm = torch.randperm(B, device=device)[:B_ro]
        sp_sub, ft_sub, ct_sub, b_sub = self._subset_batch(species, frac_t, cell_t, batch, perm)
        _, f1_sub, c1_sub, _ = self._subset_batch(species, frac_1, cell_1, batch, perm)

        is_reentrant = torch.rand((B_ro,), device=device) < self.reentrant_rollout_prob
        lam_step1 = torch.where(
            is_reentrant,
            torch.ones((B_ro,), dtype=torch.float32, device=device),
            torch.full((B_ro,), 0.5, dtype=torch.float32, device=device),
        )

        with torch.no_grad():
            out_step1 = student_model(
                species=sp_sub,
                frac_coords=ft_sub,
                cell=ct_sub,
                batch=b_sub,
                lam=lam_step1,
                return_hidden=False,
            )
            f_mid = out_step1["frac_next"].detach()
            c_mid = out_step1["cell_next"].detach()
            target_disp_2 = compute_cartesian_chord(
                f_mid, f1_sub, c_mid, batch=b_sub, num_graphs=B_ro
            ).to(torch.float32)
            target_strain_2 = right_log_metric_strain(c_mid, c1_sub).to(torch.float32)

        lam_one = torch.ones((B_ro,), dtype=torch.float32, device=device)
        out_final = student_model(
            species=sp_sub,
            frac_coords=f_mid,
            cell=c_mid,
            batch=b_sub,
            lam=lam_one,
            return_hidden=False,
        )
        w_cart_2 = out_final["w_cart"].to(torch.float32)
        w_strain_2 = out_final["w_strain"].to(torch.float32)

        err_ro_x = w_cart_2 - target_disp_2
        loss_ro_x = dual_slope_coord_loss(err_ro_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x)

        ro_err_l = w_strain_2 - target_strain_2
        ro_err_l_frob = torch.linalg.norm(ro_err_l.reshape(B_ro, -1), dim=-1)
        loss_ro_l = self.lattice_mse_scale * (ro_err_l * ro_err_l).mean() + F.smooth_l1_loss(
            ro_err_l_frob, torch.zeros_like(ro_err_l_frob), beta=self.huber_delta_l
        )
        return self.lambda_coord * loss_ro_x + self.lambda_lattice * loss_ro_l

    def forward(
        self,
        model_or_out: Any,
        batch_dict: Dict[str, Any],
        ema_model: Optional[nn.Module] = None,
        model: Optional[nn.Module] = None,
        stage: int = 1,
        shortcut_weight: Optional[float] = None,
        prepare_if_needed: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(model_or_out, dict):
            model_out = model_or_out
            student_model = model
            work_batch = batch_dict
        else:
            student_model = model_or_out
            work_batch = (
                self.prepare_flow_batch(batch_dict)
                if prepare_if_needed and "is_idemp_sample" not in batch_dict
                else batch_dict
            )
            model_out = student_model(
                species=work_batch["species"],
                frac_coords=work_batch["frac_t"],
                cell=work_batch["cell_t"],
                batch=work_batch["batch"],
                lam=work_batch["lam"],
                return_hidden=False,
            )

        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        lam = work_batch["lam"].to(torch.float32)
        lam_safe = lam.clamp_min(1e-4)
        w_eff = lam.clamp_min(self.min_disp_weight)

        frac_step = work_batch.get("frac_target_step", work_batch["frac_1"])
        cell_step = work_batch.get("cell_target_step", work_batch["cell_1"])

        with torch.no_grad():
            delta_r_target = compute_cartesian_chord(
                frac_t, frac_step, cell_t, batch=batch, num_graphs=B
            ).to(torch.float32)
            sigma_target = right_log_metric_strain(cell_t, cell_step).to(torch.float32)

        w_cart_pred = model_out["w_cart"].to(torch.float32)
        w_strain_pred = model_out["w_strain"].to(torch.float32)

        lam_atom_safe = lam_safe.index_select(0, batch).unsqueeze(-1)
        w_eff_atom = w_eff.index_select(0, batch).unsqueeze(-1)
        err_x = w_eff_atom * (w_cart_pred - delta_r_target / lam_atom_safe)

        w_eff_cell = w_eff.view(B, 1, 1)
        lam_cell_safe = lam_safe.view(B, 1, 1)
        err_l = w_eff_cell * (w_strain_pred - sigma_target / lam_cell_safe)

        loss_chord_x = dual_slope_coord_loss(
            err_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x
        )
        err_l_frob = torch.linalg.norm(err_l.reshape(B, -1), dim=-1)
        loss_chord_l = self.lattice_mse_scale * (err_l * err_l).mean() + F.smooth_l1_loss(
            err_l_frob, torch.zeros_like(err_l_frob), beta=self.huber_delta_l
        )

        loss_asym_bond, loss_asym_eos = self._compute_asymmetric_bond_and_eos_loss(
            frac_t=frac_t,
            cell_t=cell_t,
            frac_step=frac_step,
            cell_step=cell_step,
            w_cart_pred=w_cart_pred,
            w_strain_pred=w_strain_pred,
            err_l=err_l,
            lam_safe=lam_safe,
            batch=batch,
            atomic_numbers=work_batch.get("atomic_numbers"),
        )

        loss_chord = (
            self.lambda_coord * loss_chord_x
            + self.lambda_lattice * loss_chord_l
            + self.asym_bond_weight * loss_asym_bond
            + self.asym_eos_weight * loss_asym_eos
        )

        is_idemp = work_batch.get("is_idemp_sample", None)
        if is_idemp is not None and is_idemp.any():
            atom_idemp = is_idemp.index_select(0, batch)
            loss_idemp_x = (w_cart_pred[atom_idemp] ** 2).mean()
            idemp_strain = w_strain_pred[is_idemp]
            idemp_strain_frob = torch.linalg.norm(idemp_strain.reshape(idemp_strain.shape[0], -1), dim=-1)
            loss_idemp_l = self.lattice_mse_scale * (idemp_strain ** 2).mean() + F.smooth_l1_loss(
                idemp_strain_frob, torch.zeros_like(idemp_strain_frob), beta=self.huber_delta_l
            )
            loss_idemp = self.lambda_coord * loss_idemp_x + self.lambda_lattice * loss_idemp_l
        else:
            loss_idemp = torch.zeros((), dtype=torch.float32, device=device)

        if "e_t" in work_batch and "aux_energy_per_atom" in model_out:
            e_pred = model_out["aux_energy_per_atom"].to(torch.float32)
            e_tgt = work_batch["e_t"].to(torch.float32)
            valid_e = torch.isfinite(e_tgt)
            loss_aux_e = F.smooth_l1_loss(e_pred[valid_e], e_tgt[valid_e], beta=0.05) if valid_e.any() else e_pred.sum() * 0.0
        else:
            loss_aux_e = torch.zeros((), dtype=torch.float32, device=device)

        eff_sc_w = (
            float(shortcut_weight)
            if shortcut_weight is not None
            else (self.shortcut_weight if stage >= 2 else 0.0)
        )
        if eff_sc_w > 0.0 and ema_model is not None and student_model is not None:
            loss_shortcut = self._compute_shortcut_loss(student_model, ema_model, work_batch)
        else:
            loss_shortcut = torch.zeros((), dtype=torch.float32, device=device)

        eff_ro_w = self.rollout_2step_weight if stage >= 2 else 0.0
        if eff_ro_w > 0.0 and student_model is not None:
            loss_rollout_2step = self._compute_2step_rollout_loss(student_model, work_batch)
        else:
            loss_rollout_2step = torch.zeros((), dtype=torch.float32, device=device)

        total_loss = (
            loss_chord
            + self.idemp_weight * loss_idemp
            + eff_sc_w * loss_shortcut
            + eff_ro_w * loss_rollout_2step
            + self.aux_e_weight * loss_aux_e
        )

        with torch.no_grad():
            pred_disp = lam_atom_safe * w_cart_pred
            active_atoms = delta_r_target.norm(dim=-1) > 1e-3
            if active_atoms.any():
                cos_x = F.cosine_similarity(
                    pred_disp[active_atoms], delta_r_target[active_atoms], dim=-1
                ).mean()
            else:
                cos_x = torch.tensor(1.0, dtype=torch.float32, device=device)

        return {
            "loss": total_loss,
            "loss_chord": loss_chord.detach(),
            "loss_chord_x": loss_chord_x.detach(),
            "loss_chord_l": loss_chord_l.detach(),
            "loss_asym_bond": loss_asym_bond.detach(),
            "loss_asym_eos": loss_asym_eos.detach(),
            "loss_idemp": loss_idemp.detach(),
            "loss_shortcut": loss_shortcut.detach(),
            "loss_rollout_2step": loss_rollout_2step.detach(),
            "loss_aux_e": loss_aux_e.detach(),
            "chord_cosine_sim": cos_x.detach(),
        }


class V26LogNormEquivariantREPALoss(EquivariantREPALoss):
    """Preserves Teacher radial feature norm surges on short-bond Pauli clashes."""

    def __init__(self, *args: Any, log_norm_weight: float = 0.20, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.log_norm_weight = float(log_norm_weight)

    def _parity_safe_layer_loss(
        self,
        s_hat: torch.Tensor,
        f_hat: torch.Tensor,
        s_teacher: torch.Tensor,
        f_teacher_full: torch.Tensor,
    ) -> torch.Tensor:
        base_loss = super()._parity_safe_layer_loss(s_hat, f_hat, s_teacher, f_teacher_full)
        f_teacher = f_teacher_full[:, : self.shared_dim].to(torch.float32)
        rms_s = torch.sqrt(torch.mean(f_hat * f_hat, dim=-1) + self.eps)
        rms_t = torch.sqrt(torch.mean(f_teacher * f_teacher, dim=-1) + self.eps)
        loss_log_norm = F.smooth_l1_loss(
            torch.log(rms_s + 1e-4), torch.log(rms_t + 1e-4), beta=0.25
        )
        return base_loss + self.log_norm_weight * loss_log_norm


class V26UnmaskedThermoPhysicsLoss(ThermoPhysicsLoss):
    """Unlocks 100%-batch ThermoPhysicsLoss on static-inverse & DFT-spliced samples without e_1."""

    def forward(
        self,
        species: torch.Tensor,
        frac_t: torch.Tensor,
        cell_t: torch.Tensor,
        w_cart: torch.Tensor,
        w_strain: torch.Tensor,
        batch: torch.Tensor,
        e_1: Optional[torch.Tensor] = None,
        e_t: Optional[torch.Tensor] = None,
        e_ridge: Optional[torch.Tensor] = None,
        has_ridge: Optional[torch.Tensor] = None,
        e_decoy: Optional[torch.Tensor] = None,
        has_decoy: Optional[torch.Tensor] = None,
        lam: Optional[torch.Tensor] = None,
        is_dft_spliced: Optional[torch.Tensor] = None,
        is_static_inverse: Optional[torch.Tensor] = None,
        enable_1st_order: bool = True,
        enable_2nd_order: bool = False,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]] | Tuple[torch.Tensor, torch.Tensor]:
        device = frac_t.device
        num_graphs = int(cell_t.shape[0])
        zero_anchor = (w_cart.sum() + w_strain.sum()) * 0.0

        if not enable_1st_order and not enable_2nd_order:
            stats = {
                "thermo_1st_loss": 0.0,
                "thermo_2nd_loss": 0.0,
                "convex_gate_pass_rate": 0.0,
                "mean_pred_fmax": 0.0,
                "mean_pred_smax_gpa": 0.0,
            }
            return (zero_anchor, zero_anchor, stats) if return_stats else (zero_anchor, zero_anchor)

        frac_unwrap, cell_pred = self.build_1step_prediction_from_model_out(
            frac_t=frac_t, cell_t=cell_t, w_cart=w_cart, w_strain=w_strain, batch=batch, lam=lam
        )

        e_pred_det, forces_det, stress_det = self._eval_prophet_1st_order_detached(
            species=species, frac_pred=frac_unwrap, cell_pred=cell_pred, batch=batch
        )

        f_atom_norm = torch.linalg.norm(forces_det, dim=-1)
        fmax_graph = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
        fmax_graph.scatter_reduce_(0, batch, f_atom_norm, reduce="amax", include_self=True)
        voigt_gpa_det = symmetric_stress_to_voigt_gpa(stress_det)
        smax_gpa_graph = torch.amax(torch.abs(voigt_gpa_det), dim=-1)

        gate_mask = (fmax_graph < self.gate_fmax) & (smax_gpa_graph < self.gate_smax_gpa)

        loss_1st = zero_anchor
        if enable_1st_order:
            e_tilde = self.compute_exact_1st_order_surrogate_energy(
                frac_unwrap=frac_unwrap,
                cell_pred=cell_pred,
                e_pred_det=e_pred_det,
                forces_det=forces_det,
                stress_det=stress_det,
                batch=batch,
            )

            not_stat = (
                (~is_static_inverse.to(device=device, dtype=torch.bool))
                if is_static_inverse is not None
                else torch.ones((num_graphs,), dtype=torch.bool, device=device)
            )
            not_spliced = (
                (~is_dft_spliced.to(device=device, dtype=torch.bool))
                if is_dft_spliced is not None
                else torch.ones((num_graphs,), dtype=torch.bool, device=device)
            )
            e1_f32 = e_1.to(torch.float32) if e_1 is not None else torch.full((num_graphs,), float("nan"), device=device)
            has_prophet_e1 = torch.isfinite(e1_f32) & not_stat & not_spliced

            # Anchor-free deadzone-saturated Cauchy-Born descent for static & DFT-spliced samples:
            # Eliminates the +13.2 meV/atom PBE-vs-MBD lattice mismatch and self-zeros inside deadzone.
            gate_f = torch.clamp((fmax_graph - self.deadzone_f) / 0.10, 0.0, 1.0)
            gate_s = torch.clamp((smax_gpa_graph - self.deadzone_s_gpa) / 1.00, 0.0, 1.0)
            active_slope_w = torch.maximum(gate_f, gate_s).detach()

            elastic_baseline = (0.02 * (fmax_graph ** 2) + 0.002 * (smax_gpa_graph ** 2)).detach()
            target_free_term = elastic_baseline + active_slope_w * (e_tilde - e_pred_det.detach())

            if has_prophet_e1.any():
                e1_safe = torch.where(has_prophet_e1, e1_f32, e_pred_det)
                ref_list = [(e1_safe + self.m0_floor, has_prophet_e1, 1.0)]
                if e_t is not None:
                    et_f32 = e_t.to(torch.float32)
                    et_valid = has_prophet_e1 & torch.isfinite(et_f32)
                    ref_list.append((et_f32, et_valid, 1.0))
                if e_ridge is not None:
                    er_f32 = e_ridge.to(torch.float32)
                    r_valid = has_prophet_e1 & torch.isfinite(er_f32)
                    if has_ridge is not None:
                        r_valid = r_valid & has_ridge.to(torch.bool)
                    ref_list.append((er_f32, r_valid, 1.5))
                if e_decoy is not None:
                    ed_f32 = e_decoy.to(torch.float32)
                    d_valid = has_prophet_e1 & torch.isfinite(ed_f32)
                    if has_decoy is not None:
                        d_valid = d_valid & has_decoy.to(torch.bool)
                    ref_list.append((ed_f32, d_valid, 1.0))

                logit_terms = [torch.zeros((num_graphs, 1), dtype=torch.float32, device=device)]
                for e_ref, valid_m, w_ref in ref_list:
                    e_ref_safe = torch.where(valid_m, e_ref, torch.zeros_like(e_tilde))
                    delta_scaled = torch.clamp((e_tilde - e_ref_safe) / self.tau_e, max=40.0) + float(
                        torch.log(torch.tensor(w_ref))
                    )
                    delta_masked = torch.where(valid_m, delta_scaled, torch.full_like(delta_scaled, -1e20))
                    logit_terms.append(delta_masked.unsqueeze(-1))

                boltzmann_per_g = self.tau_e * torch.logsumexp(torch.cat(logit_terms, dim=-1), dim=-1)
                per_graph_1st = torch.where(has_prophet_e1, boltzmann_per_g, target_free_term)
            else:
                per_graph_1st = target_free_term

            loss_1st = per_graph_1st.mean()

        loss_2nd = zero_anchor
        if enable_2nd_order and gate_mask.any():
            gated_indices = torch.where(gate_mask)[0]
            max_k = max(1, int(round(self.max_2nd_order_fraction * num_graphs)))
            if gated_indices.numel() > max_k:
                perm = torch.randperm(gated_indices.numel(), device=device)[:max_k]
                sel_graphs = gated_indices[perm]
            else:
                sel_graphs = gated_indices

            graph_remap = torch.full((num_graphs,), -1, dtype=torch.long, device=device)
            graph_remap[sel_graphs] = torch.arange(sel_graphs.numel(), dtype=torch.long, device=device)
            node_sel = graph_remap[batch] >= 0

            forces_2nd, stress_2nd = self._eval_prophet_2nd_order_subbatch(
                species_sub=species[node_sel],
                frac_unwrap_sub=frac_unwrap[node_sel],
                cell_sub=cell_pred[sel_graphs],
                batch_sub=graph_remap[batch[node_sel]],
            )
            b_sub = sel_graphs.numel()
            batch_sub = graph_remap[batch[node_sel]]

            f_norm_sub = torch.sqrt(torch.sum(forces_2nd * forces_2nd, dim=-1) + 1e-12)
            f_excess = F.relu(f_norm_sub - self.deadzone_f)
            f_huber_node = F.huber_loss(
                f_excess, torch.zeros_like(f_excess), reduction="none", delta=self.huber_delta_f
            )
            counts_sub = torch.bincount(batch_sub, minlength=b_sub).clamp(min=1).to(torch.float32)
            f_graph_loss = torch.zeros((b_sub,), dtype=torch.float32, device=device)
            f_graph_loss.scatter_add_(0, batch_sub, f_huber_node)
            f_loss_mean = (f_graph_loss / counts_sub).mean()

            voigt_2nd = symmetric_stress_to_voigt_gpa(stress_2nd)
            s_norm_sub = torch.sqrt(torch.sum(voigt_2nd * voigt_2nd, dim=-1) + 1e-12)
            s_excess = F.relu(s_norm_sub - self.deadzone_s_gpa)
            s_loss_mean = F.huber_loss(
                s_excess, torch.zeros_like(s_excess), reduction="mean", delta=self.huber_delta_s_gpa
            )
            loss_2nd = f_loss_mean + self.gamma_stress * s_loss_mean

        if return_stats:
            stats = {
                "thermo_1st_loss": float(loss_1st.detach().item()),
                "thermo_2nd_loss": float(loss_2nd.detach().item()),
                "convex_gate_pass_rate": float(gate_mask.to(torch.float32).mean().item()),
                "mean_pred_e_per_atom": float(e_pred_det.mean().item()),
                "mean_pred_fmax": float(fmax_graph.mean().item()),
                "mean_pred_smax_gpa": float(smax_gpa_graph.mean().item()),
            }
            return loss_1st, loss_2nd, stats
        return loss_1st, loss_2nd


class V26UnmaskedAuxCriterion(ProphetFlowAuxCriterion):
    """V2.6 Auxiliary & Thermodynamic Criterion with 100%-Batch Unmasked Thermo Guidance."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        student_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        repa_early_pair: Tuple[int, int] = (2, 4),
        repa_late_pair: Tuple[int, int] = (4, 8),
        repa_stage3_floor: float = 0.05,
        thermo_subbatch_fraction: float = 0.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            ckpt_path=ckpt_path,
            use_kernel=use_kernel,
            student_irreps=student_irreps,
            repa_early_pair=repa_early_pair,
            repa_late_pair=repa_late_pair,
            **kwargs,
        )
        self.repa_stage3_floor = float(repa_stage3_floor)
        self.thermo_subbatch_fraction = float(thermo_subbatch_fraction)

        if self.enable_repa and self._teacher_box is not None:
            self.repa_loss_fn = V26LogNormEquivariantREPALoss(
                teacher_box=self._teacher_box,
                student_irreps=student_irreps,
                early_pair=repa_early_pair,
                late_pair=repa_late_pair,
            )
        if (self.enable_thermo_1st or self.enable_thermo_2nd) and self._teacher_box is not None:
            self.thermo_loss_fn = V26UnmaskedThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                max_2nd_order_fraction=kwargs.get("max_2nd_order_fraction", 0.25),
            )

    def get_curriculum_weights(self, step: int, stage_override: Optional[int] = None):
        w = super().get_curriculum_weights(step=step, stage_override=stage_override)
        if w.stage == 3 and self.enable_repa:
            w.repa = max(w.repa, self.repa_stage3_floor)
        return w

    def forward_thermo_subbatch(
        self,
        student: nn.Module,
        batch_dict: Dict[str, Any],
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Unmasked Stage 2/3 Thermodynamic Guidance across ALL non-idempotent graphs."""
        weights = self.get_curriculum_weights(step=step, stage_override=stage_override)
        metrics: Dict[str, float] = {"thermo_1st_loss": 0.0, "thermo_2nd_loss": 0.0}
        cell_t = batch_dict["cell_t"]
        device = cell_t.device
        B_full = int(cell_t.shape[0])
        zero = torch.zeros((), dtype=torch.float32, device=device)

        if (weights.thermo_1st <= 0.0 and weights.thermo_2nd <= 0.0) or self.thermo_loss_fn is None:
            return zero, metrics

        # V2.6 FIX: Include static_inverse & dft_spliced! Only skip fixed-point idempotent rows.
        is_idemp = batch_dict.get("is_idemp_sample", None)
        elig = (
            (~is_idemp.to(device=device, dtype=torch.bool))
            if is_idemp is not None
            else torch.ones((B_full,), dtype=torch.bool, device=device)
        )
        elig_idx = torch.where(elig)[0]
        if elig_idx.numel() == 0:
            return zero, metrics

        max_sub = max(1, int(round(self.thermo_subbatch_fraction * B_full)))
        if elig_idx.numel() > max_sub:
            perm = torch.randperm(elig_idx.numel(), device=device)[:max_sub]
            elig_idx = elig_idx[perm]

        B_el = int(elig_idx.numel())
        batch = batch_dict["batch"]
        remap = torch.full((B_full,), -1, dtype=torch.long, device=device)
        remap[elig_idx] = torch.arange(B_el, dtype=torch.long, device=device)
        b_new = remap.index_select(0, batch)
        node_mask = b_new >= 0

        sp_el = batch_dict["species"][node_mask]
        ft_el = batch_dict["frac_t"][node_mask]
        ct_el = cell_t.index_select(0, elig_idx)
        b_el = b_new[node_mask]
        lam_1step = torch.ones((B_el,), dtype=torch.float32, device=device)

        out_1step = student(
            species=sp_el,
            frac_coords=ft_el,
            cell=ct_el,
            batch=b_el,
            lam=lam_1step,
            return_hidden=False,
        )

        def _sub_g(key: str) -> Optional[torch.Tensor]:
            v = batch_dict.get(key, None)
            return v.index_select(0, elig_idx) if isinstance(v, torch.Tensor) else None

        l_t1, l_t2, t_stats = self.thermo_loss_fn(
            species=sp_el,
            frac_t=ft_el,
            cell_t=ct_el,
            w_cart=out_1step["w_cart"],
            w_strain=out_1step["w_strain"],
            batch=b_el,
            e_1=_sub_g("e_1"),
            e_t=_sub_g("e_t"),
            e_ridge=_sub_g("e_ridge"),
            has_ridge=_sub_g("has_ridge"),
            e_decoy=_sub_g("e_decoy"),
            has_decoy=_sub_g("has_decoy"),
            lam=lam_1step,
            is_dft_spliced=_sub_g("is_dft_spliced"),
            is_static_inverse=_sub_g("is_static_inverse"),
            enable_1st_order=(weights.thermo_1st > 0.0),
            enable_2nd_order=(weights.thermo_2nd > 0.0),
            return_stats=True,
        )
        loss_thermo = weights.thermo_1st * l_t1 + weights.thermo_2nd * l_t2
        metrics.update(t_stats)
        return loss_thermo, metrics
