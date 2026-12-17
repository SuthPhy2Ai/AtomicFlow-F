"""Isolated V2.7 Constant Hard-Regime Slow-Cook & DFT-Safe Thermo Guardrail Losses.

Strictly isolated from `v26_repulsive_physics_loss.py` and V2.3/V2.4/V2.5 baseline files:
  1. Constant Hard-Regime Flow & Shortcut Loss (`V27HardSlowCookFlowLoss`):
     - Dual-Slope Smooth-Core + Quadratic-Tail coordinate loss (`huber_delta_x = 0.030`, `gamma_tail_x = 2.5`)
     - Constant `lambda_coord = 1.0`, `lambda_lattice = 8.0`, `huber_delta_l = 0.012`, `lattice_mse_scale = 9.0`
     - Constant 6:1 Asymmetric Short-Bond Pauli Repulsive Wall (`asym_bond_weight = 0.35`, `asym_comp_ratio = 6.0`)
       + 4:1 Compressive Birch-Murnaghan Volume EOS penalty (`asym_eos_weight = 1.50`, `asym_eos_comp_ratio = 4.0`)
     - From `step >= 1,500` (`stage >= 2`), constant `rollout_2step_weight = 0.85`, `rollout_batch_ratio = 0.50`,
       `reentrant_rollout_prob = 0.50`, `shortcut_weight = 0.50`, `idemp_weight = 0.50`.
  2. DFT-Safe Thermo Guardrail (`V27DFTSafeThermoPhysicsLoss` & `V27HardSlowCookAuxCriterion`):
     - 2nd-Order Hessian strictly masks out DFT/static endpoints:
       `gate_mask = (fmax_graph < gate_fmax) & (smax_gpa_graph < gate_smax_gpa) & (~is_dft_spliced) & (~is_static_inverse)`
     - 1st-Order Dual-Deadzone:
       * Pure Prophet trajectory samples: `deadzone_f = 0.015 eV/A`, `deadzone_s_gpa = 0.15 GPa`
       * DFT-spliced / static-inverse samples: `deadzone_f_dft = 0.12 eV/A`, `deadzone_s_dft_gpa = 1.20 GPa`
         (above the P90 functional offset so it never fights the flow-matching chord loss inside the DFT basin!)
     - Force/Stress Safety Clipping before `compute_exact_1st_order_surrogate_energy`:
       * Clips `forces_det` per-atom norm to `<= max_force_clip_eV_A` (`5.0 eV/A`)
       * Clips `stress_det` Voigt magnitude to `<= max_stress_clip_gpa` (`20.0 GPa`)
       Eliminates `t1 > 5.0` single-step gradient spikes on extreme shock samples.
     - Constant auxiliary weights (`repa = 0.15`, `basin = 0.05`, `disp = 0.02`) across all steps, and constant
       thermodynamic weights (`thermo_1st = 0.05`, `thermo_2nd = 0.02`) for `step >= warmup_steps` (`1,500`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prophet_flow.losses.combined_curriculum import ProphetFlowAuxCriterion
from prophet_flow.losses.equivariant_repa import DEFAULT_PROPHET_CKPT
from prophet_flow.losses.thermo_physics import (
    ThermoPhysicsLoss,
    symmetric_stress_to_voigt_gpa,
)
from prophet_flow.losses.v26_repulsive_physics_loss import (
    V26LogNormEquivariantREPALoss,
    V26RepulsiveFlowShortcutLoss,
    dual_slope_coord_loss,
)
from prophet_flow.manifold.crystal_quotient import compute_cartesian_chord
from prophet_flow.manifold.log_metric_strain import right_log_metric_strain

# First-principles DFT / MPRelaxSet GGA+U + open-shell 3d/4f/5f + interstitial H periodic groups
# (100% independent of any downstream benchmark test statistics):
#   - Interstitial proton: H(1)
#   - Open-shell 3d magnetic + MPRelaxSet GGA+U d-block: Ti(22), V(23), Cr(24), Mn(25), Fe(26), Co(27), Ni(28), Mo(42), W(74)
#   - Mixed-valence 4f lanthanides & open-shell 5f actinides: Ce(58), Eu(63), Yb(70), Th(90), Pa(91), U(92), Np(93), Pu(94)
_HARD_TAIL_Z_TUPLE: Tuple[int, ...] = (
    1, 22, 23, 24, 25, 26, 27, 28, 42, 58, 63, 70, 74, 90, 91, 92, 93, 94
)


def weighted_dual_slope_coord_loss(
    err_x: torch.Tensor,
    delta_x: float = 0.030,
    gamma_tail: float = 2.5,
    atom_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """O(3)-invariant smooth-core + quadratic-tail coordinate loss with optional mean-1 atom importance weights."""
    sq_norm = torch.sum(err_x * err_x, dim=-1)
    per_atom = (torch.sqrt(sq_norm + delta_x * delta_x) - delta_x) + gamma_tail * sq_norm
    if atom_weights is not None:
        return (per_atom * atom_weights).mean()
    return per_atom.mean()


@dataclass
class V27CurriculumWeights:
    stage: int
    repa: float
    basin: float
    disp: float
    thermo_1st: float
    thermo_2nd: float
    repa_layer_pair: Tuple[int, int]


class V27HardSlowCookFlowLoss(V26RepulsiveFlowShortcutLoss):
    """V2.7 Constant Hard-Regime Flow & Shortcut Loss with 2-Step Pauli Rollout Closure & 3d/5f Hard-Tail Weighting."""

    def __init__(
        self,
        lambda_coord: float = 1.0,
        lambda_lattice: float = 8.0,
        huber_delta_x: float = 0.030,
        huber_delta_l: float = 0.012,
        gamma_tail_x: float = 2.5,
        lattice_mse_scale: float = 9.0,
        asym_bond_weight: float = 0.35,
        asym_eos_weight: float = 1.50,
        asym_comp_ratio: float = 6.0,
        asym_pauli_quad: float = 25.0,
        asym_eos_comp_ratio: float = 4.0,
        bond_cutoff: float = 3.6,
        reentrant_rollout_prob: float = 0.50,
        rollout_2step_weight: float = 0.85,
        rollout_batch_ratio: float = 0.50,
        shortcut_weight: float = 0.50,
        idemp_weight: float = 0.50,
        hard_element_boost: float = 0.0,
        high_strain_boost: float = 0.0,
        high_strain_thresh: float = 0.08,
        rollout_include_pauli: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lambda_coord=lambda_coord,
            lambda_lattice=lambda_lattice,
            huber_delta_x=huber_delta_x,
            huber_delta_l=huber_delta_l,
            gamma_tail_x=gamma_tail_x,
            lattice_mse_scale=lattice_mse_scale,
            asym_bond_weight=asym_bond_weight,
            asym_eos_weight=asym_eos_weight,
            asym_comp_ratio=asym_comp_ratio,
            asym_pauli_quad=asym_pauli_quad,
            asym_eos_comp_ratio=asym_eos_comp_ratio,
            bond_cutoff=bond_cutoff,
            reentrant_rollout_prob=reentrant_rollout_prob,
            rollout_2step_weight=rollout_2step_weight,
            rollout_batch_ratio=rollout_batch_ratio,
            shortcut_weight=shortcut_weight,
            idemp_weight=idemp_weight,
            **kwargs,
        )
        self.hard_element_boost = float(hard_element_boost)
        self.high_strain_boost = float(high_strain_boost)
        self.high_strain_thresh = float(high_strain_thresh)
        self.rollout_include_pauli = bool(rollout_include_pauli)
        lut = torch.zeros((120,), dtype=torch.bool)
        for z_val in _HARD_TAIL_Z_TUPLE:
            lut[int(z_val)] = True
        self.register_buffer("_hard_tail_z_lut", lut, persistent=False)

    @torch.no_grad()
    def _compute_hard_tail_weights(
        self,
        atomic_numbers: Optional[torch.Tensor],
        sigma_full: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        is_idemp: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Computes mean-1 per-graph [B] and per-atom [N] weights for d/f/H groups & high-strain cells."""
        if self.hard_element_boost <= 0.0 and self.high_strain_boost <= 0.0:
            return None, None

        device = sigma_full.device
        w_graph = torch.ones((num_graphs,), dtype=torch.float32, device=device)
        active_g = (
            (~is_idemp.to(device=device, dtype=torch.bool)).to(torch.float32)
            if is_idemp is not None
            else torch.ones((num_graphs,), dtype=torch.float32, device=device)
        )

        if self.hard_element_boost > 0.0 and atomic_numbers is not None and atomic_numbers.numel() == batch.numel():
            z_clamped = atomic_numbers.to(device=device, dtype=torch.long).clamp(0, self._hard_tail_z_lut.numel() - 1)
            atom_is_hard = self._hard_tail_z_lut.to(device)[z_clamped].to(torch.float32)
            graph_has_hard = torch.zeros((num_graphs,), dtype=torch.float32, device=device)
            graph_has_hard.scatter_reduce_(0, batch, atom_is_hard, reduce="amax", include_self=True)
            w_graph = w_graph + self.hard_element_boost * (graph_has_hard * active_g)

        if self.high_strain_boost > 0.0:
            strain_frob = torch.linalg.norm(sigma_full.reshape(num_graphs, -1), dim=-1)
            is_high_strain = (strain_frob > self.high_strain_thresh).to(torch.float32)
            w_graph = w_graph + self.high_strain_boost * (is_high_strain * active_g)

        if is_idemp is not None and active_g.sum() > 0.5:
            active_mean = (w_graph * active_g).sum() / active_g.sum().clamp(min=1.0)
            w_graph = torch.where(active_g > 0.5, w_graph / active_mean.clamp(min=1e-6), torch.ones_like(w_graph))
        else:
            w_graph = w_graph / w_graph.mean().clamp(min=1e-6)

        w_atom = w_graph.index_select(0, batch)
        if is_idemp is not None:
            active_a = active_g.index_select(0, batch)
            if active_a.sum() > 0.5:
                active_a_mean = (w_atom * active_a).sum() / active_a.sum().clamp(min=1.0)
                w_atom = torch.where(active_a > 0.5, w_atom / active_a_mean.clamp(min=1e-6), torch.ones_like(w_atom))
            else:
                w_atom = w_atom / w_atom.mean().clamp(min=1e-6)
        else:
            w_atom = w_atom / w_atom.mean().clamp(min=1e-6)
        return w_graph, w_atom

    def _compute_2step_rollout_loss(
        self,
        student_model: nn.Module,
        work_batch: Dict[str, Any],
    ) -> torch.Tensor:
        """2-Step Self-Generated Rollout Closure with terminal Pauli/EOS barrier & 3d/5f hard-tail weighting."""
        frac_t = work_batch["frac_t"]
        cell_t = work_batch["cell_t"]
        frac_1 = work_batch["frac_1"]
        cell_1 = work_batch["cell_1"]
        species = work_batch["species"]
        batch = work_batch["batch"]
        B = int(cell_t.shape[0])
        device = frac_t.device

        B_ro = max(1, int(round(B * self.rollout_batch_ratio)))
        # Sort sampled graph indices ascending so `b_sub` remains monotonically sorted 0..B_ro-1
        perm, _ = torch.sort(torch.randperm(B, device=device)[:B_ro])
        sp_sub, ft_sub, ct_sub, b_sub = self._subset_batch(species, frac_t, cell_t, batch, perm)
        _, f1_sub, c1_sub, _ = self._subset_batch(species, frac_1, cell_1, batch, perm)

        z_full = work_batch.get("atomic_numbers", None)
        if isinstance(z_full, torch.Tensor) and z_full.numel() == species.numel():
            z_sub, _, _, _ = self._subset_batch(z_full, frac_t, cell_t, batch, perm)
        else:
            z_sub = None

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
            init_strain_sub = right_log_metric_strain(ct_sub, c1_sub).to(torch.float32)

        is_idemp_full = work_batch.get("is_idemp_sample", None)
        is_idemp_sub = (
            is_idemp_full.index_select(0, perm)
            if isinstance(is_idemp_full, torch.Tensor) and is_idemp_full.numel() == B
            else None
        )
        w_g_ro, w_a_ro = self._compute_hard_tail_weights(
            atomic_numbers=z_sub,
            sigma_full=init_strain_sub,
            batch=b_sub,
            num_graphs=B_ro,
            is_idemp=is_idemp_sub,
        )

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
        loss_ro_x = weighted_dual_slope_coord_loss(
            err_ro_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a_ro
        )

        ro_err_l = w_strain_2 - target_strain_2
        ro_err_l_frob = torch.linalg.norm(ro_err_l.reshape(B_ro, -1), dim=-1)
        if w_g_ro is not None:
            ro_mse_per_g = (ro_err_l * ro_err_l).reshape(B_ro, -1).mean(dim=-1)
            ro_huber_per_g = F.smooth_l1_loss(
                ro_err_l_frob, torch.zeros_like(ro_err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            loss_ro_l = ((self.lattice_mse_scale * ro_mse_per_g + ro_huber_per_g) * w_g_ro).mean()
        else:
            loss_ro_l = self.lattice_mse_scale * (ro_err_l * ro_err_l).mean() + F.smooth_l1_loss(
                ro_err_l_frob, torch.zeros_like(ro_err_l_frob), beta=self.huber_delta_l
            )

        loss_ro_total = self.lambda_coord * loss_ro_x + self.lambda_lattice * loss_ro_l

        if self.rollout_include_pauli and (self.asym_bond_weight > 0.0 or self.asym_eos_weight > 0.0):
            loss_ro_bond, loss_ro_eos = self._compute_asymmetric_bond_and_eos_loss(
                frac_t=f_mid,
                cell_t=c_mid,
                frac_step=f1_sub,
                cell_step=c1_sub,
                w_cart_pred=w_cart_2,
                w_strain_pred=w_strain_2,
                err_l=ro_err_l,
                lam_safe=lam_one,
                batch=b_sub,
                atomic_numbers=z_sub,
            )
            loss_ro_total = (
                loss_ro_total
                + self.asym_bond_weight * loss_ro_bond
                + self.asym_eos_weight * loss_ro_eos
            )

        return loss_ro_total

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
                self.prepare_flow_batch(batch_dict, inject_idemp=(stage >= 2))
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
        is_idemp = work_batch.get("is_idemp_sample", None)

        with torch.no_grad():
            delta_r_target = compute_cartesian_chord(
                frac_t, frac_step, cell_t, batch=batch, num_graphs=B
            ).to(torch.float32)
            sigma_target = right_log_metric_strain(cell_t, cell_step).to(torch.float32)
            sigma_full = (
                right_log_metric_strain(cell_t, work_batch["cell_1"]).to(torch.float32)
                if "cell_1" in work_batch
                else (sigma_target / lam_safe.view(B, 1, 1))
            )
            w_g, w_a = self._compute_hard_tail_weights(
                atomic_numbers=work_batch.get("atomic_numbers", None),
                sigma_full=sigma_full,
                batch=batch,
                num_graphs=B,
                is_idemp=is_idemp,
            )

        w_cart_pred = model_out["w_cart"].to(torch.float32)
        w_strain_pred = model_out["w_strain"].to(torch.float32)

        lam_atom_safe = lam_safe.index_select(0, batch).unsqueeze(-1)
        w_eff_atom = w_eff.index_select(0, batch).unsqueeze(-1)
        err_x = w_eff_atom * (w_cart_pred - delta_r_target / lam_atom_safe)

        w_eff_cell = w_eff.view(B, 1, 1)
        lam_cell_safe = lam_safe.view(B, 1, 1)
        err_l = w_eff_cell * (w_strain_pred - sigma_target / lam_cell_safe)

        loss_chord_x = weighted_dual_slope_coord_loss(
            err_x, delta_x=self.huber_delta_x, gamma_tail=self.gamma_tail_x, atom_weights=w_a
        )
        err_l_frob = torch.linalg.norm(err_l.reshape(B, -1), dim=-1)
        if w_g is not None:
            mse_per_g = (err_l * err_l).reshape(B, -1).mean(dim=-1)
            huber_per_g = F.smooth_l1_loss(
                err_l_frob, torch.zeros_like(err_l_frob), reduction="none", beta=self.huber_delta_l
            )
            loss_chord_l = ((self.lattice_mse_scale * mse_per_g + huber_per_g) * w_g).mean()
        else:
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

        eff_idemp_w = self.idemp_weight if stage >= 2 else 0.0
        total_loss = (
            loss_chord
            + eff_idemp_w * loss_idemp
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


class V27DFTSafeThermoPhysicsLoss(ThermoPhysicsLoss):
    """V2.7 DFT-Safe Thermodynamic Guardrail with Dual-Deadzone, 2nd-Order DFT Masking & Force/Stress Clipping."""

    def __init__(
        self,
        *args: Any,
        deadzone_f: float = 0.015,
        deadzone_s_gpa: float = 0.15,
        deadzone_f_dft: float = 0.12,
        deadzone_s_dft_gpa: float = 1.20,
        max_force_clip_eV_A: float = 5.0,
        max_stress_clip_gpa: float = 20.0,
        **kwargs: Any,
    ) -> None:
        f_clip_max = kwargs.pop("f_clip_max", max_force_clip_eV_A)
        sigma_clip_max_gpa = kwargs.pop("sigma_clip_max_gpa", max_stress_clip_gpa * 2.0)
        super().__init__(
            *args,
            deadzone_f=deadzone_f,
            deadzone_s_gpa=deadzone_s_gpa,
            f_clip_max=f_clip_max,
            sigma_clip_max_gpa=sigma_clip_max_gpa,
            **kwargs,
        )
        self.deadzone_f_dft = float(deadzone_f_dft)
        self.deadzone_s_dft_gpa = float(deadzone_s_dft_gpa)
        self.max_force_clip_eV_A = float(max_force_clip_eV_A)
        self.max_stress_clip_gpa = float(max_stress_clip_gpa)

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

        is_stat_bool = (
            is_static_inverse.to(device=device, dtype=torch.bool)
            if is_static_inverse is not None
            else torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        )
        is_spliced_bool = (
            is_dft_spliced.to(device=device, dtype=torch.bool)
            if is_dft_spliced is not None
            else torch.zeros((num_graphs,), dtype=torch.bool, device=device)
        )
        is_dft_or_static = is_stat_bool | is_spliced_bool

        # Fix 1: 2nd-Order Hessian strictly masks out DFT-spliced and static-inverse endpoints!
        gate_mask = (
            (fmax_graph < self.gate_fmax)
            & (smax_gpa_graph < self.gate_smax_gpa)
            & (~is_spliced_bool)
            & (~is_stat_bool)
        )

        loss_1st = zero_anchor
        if enable_1st_order:
            # Dual-Deadzone per graph: 0.12 eV/A & 1.20 GPa on DFT/static; 0.015 eV/A & 0.15 GPa on Prophet
            dz_f_vec = torch.where(
                is_dft_or_static,
                torch.full((num_graphs,), self.deadzone_f_dft, dtype=torch.float32, device=device),
                torch.full((num_graphs,), self.deadzone_f, dtype=torch.float32, device=device),
            )
            dz_s_vec = torch.where(
                is_dft_or_static,
                torch.full((num_graphs,), self.deadzone_s_dft_gpa, dtype=torch.float32, device=device),
                torch.full((num_graphs,), self.deadzone_s_gpa, dtype=torch.float32, device=device),
            )

            # 1. Per-atom [N] O(3)-equivariant radial soft-thresholding + upper force clip (<= 5.0 eV/A)
            dz_f_atom = dz_f_vec.index_select(0, batch)
            f_clipped_mag = torch.clamp(f_atom_norm, max=self.max_force_clip_eV_A)
            f_eff_mag = F.relu(f_clipped_mag - dz_f_atom)
            forces_det_safe = forces_det * (f_eff_mag / (f_atom_norm + 1e-12)).unsqueeze(-1)

            # 2. Per-graph [B] O(3)-equivariant radial soft-thresholding + upper stress clip (<= 20.0 GPa)
            s_clipped_mag = torch.clamp(smax_gpa_graph, max=self.max_stress_clip_gpa)
            s_eff_mag = F.relu(s_clipped_mag - dz_s_vec)
            stress_det_safe = stress_det * (s_eff_mag / (smax_gpa_graph + 1e-12)).view(num_graphs, 1, 1)

            e_tilde = self.compute_exact_1st_order_surrogate_energy(
                frac_unwrap=frac_unwrap,
                cell_pred=cell_pred,
                e_pred_det=e_pred_det,
                forces_det=forces_det_safe,
                stress_det=stress_det_safe,
                batch=batch,
            )

            e1_f32 = (
                e_1.to(torch.float32)
                if e_1 is not None
                else torch.full((num_graphs,), float("nan"), device=device)
            )
            has_prophet_e1 = torch.isfinite(e1_f32) & (~is_dft_or_static)

            fmax_clipped = torch.clamp(fmax_graph, max=self.max_force_clip_eV_A)
            f_exc_base = F.relu(fmax_clipped - dz_f_vec)
            s_exc_base = s_eff_mag
            elastic_baseline = (0.02 * (f_exc_base ** 2) + 0.002 * (s_exc_base ** 2)).detach()
            target_free_term = elastic_baseline + (e_tilde - e_pred_det.detach())

            if has_prophet_e1.any():
                e1_safe = torch.where(has_prophet_e1, e1_f32, e_pred_det)
                ref_list = [(e1_safe + self.m0_floor, has_prophet_e1, 1.0)]
                if e_t is not None:
                    et_raw = e_t.to(torch.float32)
                    et_valid = has_prophet_e1 & torch.isfinite(et_raw)
                    et_f32 = torch.maximum(et_raw, e1_safe + self.m0_floor)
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
                sel_graphs, _ = torch.sort(gated_indices[perm])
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


class V27HardSlowCookAuxCriterion(ProphetFlowAuxCriterion):
    """V2.7 Constant-Weight Auxiliary & DFT-Safe Thermodynamic Criterion with 2-Step Terminal Rollout Thermo."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_PROPHET_CKPT,
        use_kernel: bool = True,
        student_irreps: str = "256x0e + 96x1o + 64x2e + 32x3o + 32x4e",
        repa_early_pair: Tuple[int, int] = (2, 4),
        repa_late_pair: Tuple[int, int] = (4, 8),
        thermo_subbatch_fraction: float = 0.50,
        thermo_2step_prob: float = 0.0,
        w_repa: float = 0.15,
        w_basin: float = 0.05,
        w_disp: float = 0.02,
        w_thermo_1st: float = 0.05,
        w_thermo_2nd: float = 0.02,
        deadzone_f: float = 0.015,
        deadzone_s_gpa: float = 0.15,
        deadzone_f_dft: float = 0.12,
        deadzone_s_dft_gpa: float = 1.20,
        max_force_clip_eV_A: float = 5.0,
        max_stress_clip_gpa: float = 20.0,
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
        # Override parent max(1, stage1_steps) so warm-restart Cycle 02+ can set stage1_steps = 0 cleanly!
        self.stage1_steps = max(0, int(kwargs.get("stage1_steps", 1500)))
        self.thermo_subbatch_fraction = float(thermo_subbatch_fraction)
        self.thermo_2step_prob = float(thermo_2step_prob)
        self.w_repa = float(w_repa)
        self.w_basin = float(w_basin)
        self.w_disp = float(w_disp)
        self.w_thermo_1st = float(w_thermo_1st)
        self.w_thermo_2nd = float(w_thermo_2nd)
        self.repa_late_pair_cfg = tuple(repa_late_pair)

        if self.enable_repa and self._teacher_box is not None:
            self.repa_loss_fn = V26LogNormEquivariantREPALoss(
                teacher_box=self._teacher_box,
                student_irreps=student_irreps,
                early_pair=repa_early_pair,
                late_pair=repa_late_pair,
            )
        if (self.enable_thermo_1st or self.enable_thermo_2nd) and self._teacher_box is not None:
            self.thermo_loss_fn = V27DFTSafeThermoPhysicsLoss(
                teacher_box=self._teacher_box,
                deadzone_f=deadzone_f,
                deadzone_s_gpa=deadzone_s_gpa,
                deadzone_f_dft=deadzone_f_dft,
                deadzone_s_dft_gpa=deadzone_s_dft_gpa,
                max_force_clip_eV_A=max_force_clip_eV_A,
                max_stress_clip_gpa=max_stress_clip_gpa,
                max_2nd_order_fraction=kwargs.get("max_2nd_order_fraction", 0.25),
            )

    def get_curriculum_weights(
        self, step: int, stage_override: Optional[int] = None
    ) -> V27CurriculumWeights:
        if stage_override is not None:
            stage = int(stage_override)
        elif step < self.stage1_steps:
            stage = 1
        elif step < self.stage1_steps + self.stage2_steps:
            stage = 2
        else:
            stage = 3

        is_post_warmup = (stage >= 2)
        return V27CurriculumWeights(
            stage=stage,
            repa=self.w_repa if self.enable_repa else 0.0,
            basin=self.w_basin if self.enable_basin else 0.0,
            disp=self.w_disp if self.enable_disp else 0.0,
            thermo_1st=(self.w_thermo_1st if (is_post_warmup and self.enable_thermo_1st) else 0.0),
            thermo_2nd=(self.w_thermo_2nd if (is_post_warmup and self.enable_thermo_2nd) else 0.0),
            repa_layer_pair=self.repa_late_pair_cfg,
        )

    def forward_thermo_subbatch(
        self,
        student: nn.Module,
        batch_dict: Dict[str, Any],
        step: int,
        stage_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        weights = self.get_curriculum_weights(step=step, stage_override=stage_override)
        metrics: Dict[str, float] = {"thermo_1st_loss": 0.0, "thermo_2nd_loss": 0.0}
        cell_t = batch_dict["cell_t"]
        device = cell_t.device
        B_full = int(cell_t.shape[0])
        zero = torch.zeros((), dtype=torch.float32, device=device)

        if (weights.thermo_1st <= 0.0 and weights.thermo_2nd <= 0.0) or self.thermo_loss_fn is None:
            return zero, metrics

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
            elig_idx, _ = torch.sort(elig_idx[perm])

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
        use_2step_g = torch.zeros((B_el,), dtype=torch.bool, device=device)

        if self.thermo_2step_prob > 0.0 and weights.stage >= 2:
            use_2step_g = torch.rand((B_el,), device=device) < self.thermo_2step_prob
            if use_2step_g.any():
                idx_2 = torch.where(use_2step_g)[0]
                B_2 = int(idx_2.numel())
                remap_2 = torch.full((B_el,), -1, dtype=torch.long, device=device)
                remap_2[idx_2] = torch.arange(B_2, dtype=torch.long, device=device)
                b_2_full = remap_2.index_select(0, b_el)
                atom_2step = b_2_full >= 0
                lam_half = torch.full((B_2,), 0.5, dtype=torch.float32, device=device)
                with torch.no_grad():
                    out_mid = student(
                        species=sp_el[atom_2step],
                        frac_coords=ft_el[atom_2step],
                        cell=ct_el.index_select(0, idx_2),
                        batch=b_2_full[atom_2step],
                        lam=lam_half,
                        return_hidden=False,
                    )
                    f_mid = out_mid["frac_next"].detach()
                    c_mid = out_mid["cell_next"].detach()
                ft_el = ft_el.clone()
                ct_el = ct_el.clone()
                ft_el[atom_2step] = f_mid.to(dtype=ft_el.dtype)
                ct_el[idx_2] = c_mid.to(dtype=ct_el.dtype)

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

        et_sub = _sub_g("e_t")
        if et_sub is not None and use_2step_g.any():
            et_sub = et_sub.clone().to(torch.float32)
            et_sub[use_2step_g] = float("nan")

        l_t1, l_t2, t_stats = self.thermo_loss_fn(
            species=sp_el,
            frac_t=ft_el,
            cell_t=ct_el,
            w_cart=out_1step["w_cart"],
            w_strain=out_1step["w_strain"],
            batch=b_el,
            e_1=_sub_g("e_1"),
            e_t=et_sub,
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
